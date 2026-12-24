#include "../plugins/nccl/nccl_net_proto.c"

static bool check_legacy_sliced_generation(uint16_t gen_idx)
{
    vxfec_recv_comm_t *comm = calloc(1, sizeof(*comm));
    if (!comm)
        return false;
    comm->features = VXFEC_HELLO_SLICE;
    vxfec_rx_req_t *req = &comm->rx_pool[0];
    req->in_use = true;
    req->rdma_cts_sent = true;
    req->cts_token = 1u;

    /* main's wire format has a 14-bit generation followed by a 7-bit ESI. */
    uint32_t imm = (1u << 31u) | (1u << 22u) | ((uint32_t)gen_idx << 7u);
    rx_process_rdma_imm(comm, 2u, imm | 126u, 1u);
    vxfec_rx_slot_t *slot = &comm->slots[0];
    *slot = (vxfec_rx_slot_t){.active = true,
                              .bound_req = req,
                              .sys_bitmap = slot->inline_bitmap,
                              .K = 128u,
                              .sym_T = 4u,
                              .total_bytes = 512u,
                              .gen_idx = gen_idx,
                              .num_gens = 16384u};
    comm->active_slot_mask[0] = 1u;
    rx_replay_early_rdma_syms(comm, slot, 2u);
    rx_process_rdma_imm(comm, 1u, imm | 127u, 3u);
    bool ok = req->early_rdma_cnt == 0 && slot->rx_sys_cnt == 2 && slot->sys_bitmap[15] == 0xc0u && slot->rx_qp_pkts[1] == 1 &&
              slot->rx_qp_pkts[2] == 1 && slot->rx_rep_cnt == 0;
    free(req->early_rdma_syms);
    free(comm);
    return ok;
}

static bool check_cts_repair_arena(uint8_t features)
{
    vxfec_send_comm_t *comm = calloc(1, sizeof(*comm));
    if (!comm)
        return false;
    comm->features = features;
    /* An unversioned listener can advertise a repair arena in its CTS. */
    vxfec_rdma_cts_pkt_t cts = {.hdr = {.K = 1u, .flags = 1u, .rx_pkts = 123u, .ecn_port_mask = 321u, .ir_count = 64u},
                                .remote_iova = 456u,
                                .remote_rkey = 654u,
                                .max_bytes = 4096u};
    tx_handle_rdma_cts(comm, (const uint8_t *)&cts, sizeof(cts));
    const vxfec_cts_entry_t *entry = &comm->cts_ring[0];
    bool repair = (features & VXFEC_HELLO_RDMA_REPAIR) != 0u;
    bool ok = entry->valid && entry->remote_iova == cts.remote_iova && entry->remote_rkey == cts.remote_rkey &&
              entry->rep_iova == (repair ? 123u : 0u) && entry->rep_rkey == (repair ? 321u : 0u) &&
              entry->rep_slots == (repair ? 64u : 0u);
    free(comm);
    return ok;
}

static bool check_direct_repairs(uint8_t initial_codec, uint8_t rq_codec)
{
    vxfec_rx_slot_t slot = {.flags = initial_codec, .K = 8u, .sym_T = 4u};
    const uint8_t parity[] = {17, 24, 39, 42};
    rx_apply_direct_rep_sym(NULL, &slot, 0u, 0u, parity, false, 1u);
    bool ok = slot.rx_rep_cnt == 1u && slot.rep_esis[0] == slot.K && memcmp(slot.rep_data, parity, sizeof(parity)) == 0;

    if (initial_codec == WIRE_FLAG_RS_CAUCHY8) {
        rx_promote_slot_to_rq(&slot, rq_codec);
        /* Another RS8 write completes after the switch, on a different rail. */
        rx_apply_direct_rep_sym(NULL, &slot, 1u, 1u, parity, false, 2u);
        ok = ok && slot.rx_rep_cnt == 0u && slot.max_rep_esi == 255u && slot.rx_pkt_cnt == 2u && slot.rx_qp_pkts[1] == 1u;
    }
    free(slot.rep_esis);
    free(slot.rep_data);
    return ok;
}

static bool check_rep_slot_quarantine(void)
{
    vxfec_send_comm_t *comm = calloc(1, sizeof(*comm));
    if (!comm)
        return false;
    vxfec_tx_slot_t *req = &comm->tx_pool[0];
    req->slot_idx = 0u;
    req->rdma_rep_slots = 1u;
    uint8_t s0 = 0xffu;
    uint64_t t0 = mono_ns();
    bool ok = tx_alloc_rx_rep_slot(comm, req, t0, &s0) && s0 == 0u;
    tx_deactivate_slot(comm, req, false);
    /* slot 0 must stay quarantined immediately after PKT_DONE */
    uint8_t s1 = 0xffu;
    ok = ok && !tx_alloc_rx_rep_slot(comm, req, t0, &s1);
    /* once quarantine expires, slot 0 is reusable */
    ok = ok && tx_alloc_rx_rep_slot(comm, req, comm->rx_rep_ready_ns[0], &s1) && s1 == 0u;
    free(comm);
    return ok;
}

static bool open_loopback_udp_pair(int tx_fds[4], int rx_fds[4], struct sockaddr_in peer_addrs[4])
{
    for (int i = 0; i < 4; i++) {
        tx_fds[i] = -1;
        rx_fds[i] = -1;
    }
    for (int i = 0; i < 4; i++) {
        rx_fds[i] = socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        tx_fds[i] = socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (rx_fds[i] < 0 || tx_fds[i] < 0)
            return false;
        struct sockaddr_in bind_addr = {
            .sin_family = AF_INET,
            .sin_addr.s_addr = htonl(INADDR_LOOPBACK),
            .sin_port = 0,
        };
        socklen_t slen = sizeof(bind_addr);
        if (bind(rx_fds[i], (const struct sockaddr *)&bind_addr, sizeof(bind_addr)) != 0 ||
            getsockname(rx_fds[i], (struct sockaddr *)&peer_addrs[i], &slen) != 0)
            return false;
    }
    return true;
}

static void close_loopback_udp_pair(int tx_fds[4], int rx_fds[4])
{
    for (int i = 0; i < 4; i++) {
        if (tx_fds[i] >= 0)
            close(tx_fds[i]);
        if (rx_fds[i] >= 0)
            close(rx_fds[i]);
    }
}

static uint32_t drain_fd_pkts(int fd)
{
    uint32_t cnt = 0u;
    uint8_t buf[256];
    while (recv(fd, buf, sizeof(buf), MSG_DONTWAIT) >= 0)
        cnt++;
    return cnt;
}

static void apply_port_feedback(vxfec_tx_slot_t *req, uint32_t delay_mask, const uint16_t *counts, size_t len, bool has_loss,
                                uint16_t min_loss_delta)
{
    tx_port_feedback_t fb = tx_parse_port_feedback(req, (const uint8_t *)counts, len);
    tx_update_port_feedback_delay(req, 0u, 0u, delay_mask, &fb, has_loss, min_loss_delta);
}

/* verify uniform abort rotation, probe-preserving PKT_TAIL selection, and single-credit probes */
static bool check_swrr_proto_invariants(void)
{
    vxfec_send_comm_t *comm = calloc(1, sizeof(*comm));
    if (!comm)
        return false;
    int tx_fds[4], rx_fds[4];
    bool ok = open_loopback_udp_pair(tx_fds, rx_fds, comm->peer_data);
    if (!ok) {
        close_loopback_udp_pair(tx_fds, rx_fds);
        free(comm);
        return false;
    }

    comm->ctrl_fd = -1;
    comm->num_ports = 4u;
    comm->cookie = 0x11223344u;
    for (int i = 0; i < 4; i++)
        comm->fds[i] = tx_fds[i];
    swrr_ring_init(&comm->swrr_ring, 4u, 0xA5A5A5A55A5A5A5AULL);

    /* skew weights heavily (ports 0..2 at w=1, port 3 at w=61) and check uniform PKT_ERR rotation */
    comm->has_nonuniform_weights = swrr_ring_update(&comm->swrr_ring, 0u, 0x7u, &comm->loss_evicted_mask, 0u, false);
    uint32_t saved_cursor = comm->swrr_ring.cursor;
    (void)tx_emit_abort_pkt(comm, 10u, 20u, 3u, 2);
    uint32_t init_ports_hit = 0u;
    uint32_t tot_abort_rx[4] = {0};
    for (int i = 0; i < 4; i++) {
        uint32_t got = drain_fd_pkts(rx_fds[i]);
        if (got > 0u)
            init_ports_hit++;
        tot_abort_rx[i] += got;
    }
    for (int r = 0; r < 6; r++)
        (void)tx_emit_abort_pkt(comm, 10u, 20u, 3u, 1);
    for (int i = 0; i < 4; i++)
        tot_abort_rx[i] += drain_fd_pkts(rx_fds[i]);
    ok = (init_ports_hit == 2u) && (comm->swrr_ring.cursor == saved_cursor) && (tot_abort_rx[0] == 2u) && (tot_abort_rx[1] == 2u) &&
         (tot_abort_rx[2] == 2u) && (tot_abort_rx[3] == 2u);

    /* K = m - 1 data draws + 1 PKT_TAIL per generation must not phase-lock or starve port 0 probes */
    swrr_ring_init(&comm->swrr_ring, 4u, 0ULL);
    comm->loss_evicted_mask = 0u;
    comm->has_nonuniform_weights = swrr_ring_update(&comm->swrr_ring, 0u, 0x1u, &comm->loss_evicted_mask, 0u, false);
    vxfec_wire_hdr_t thdr = {.magic = VXFEC_NET_MAGIC, .cookie = comm->cookie, .pkt_type = PKT_TAIL};
    uint32_t data_probes_p0 = 0u;
    for (uint32_t gen = 0u; gen < 64u; gen++) {
        for (uint32_t s = 0u; s < 63u; s++) {
            if (swrr_ring_next(&comm->swrr_ring) == 0u)
                data_probes_p0++;
        }
        tx_send_pkt_single(comm, &thdr, sizeof(thdr), NULL, 0u);
    }
    uint32_t tail_rx[4];
    for (int i = 0; i < 4; i++)
        tail_rx[i] = drain_fd_pkts(rx_fds[i]);
    ok = ok && (tail_rx[0] == 0u) && (tail_rx[1] >= 21u) && (tail_rx[2] >= 21u) && (tail_rx[3] >= 21u) && (data_probes_p0 >= 62u);

    /* PKT_TAIL must rotate evenly across eligible ports following a contiguous evicted run */
    swrr_ring_init(&comm->swrr_ring, 4u, 0ULL);
    comm->loss_evicted_mask = 0u;
    comm->tail_port_cursor = 0u;
    comm->has_nonuniform_weights = swrr_ring_update(&comm->swrr_ring, 0u, 0x3u, &comm->loss_evicted_mask, 0u, false);
    for (uint32_t t = 0u; t < 16u; t++)
        tx_send_pkt_single(comm, &thdr, sizeof(thdr), NULL, 0u);
    for (int i = 0; i < 4; i++)
        tail_rx[i] = drain_fd_pkts(rx_fds[i]);
    ok = ok && (tail_rx[0] == 0u) && (tail_rx[1] == 0u) && (tail_rx[2] == 8u) && (tail_rx[3] == 8u);

    /* a single probe packet on port 0 must only be credited once across SACK/HARQ_IR/DONE */
    swrr_ring_init(&comm->swrr_ring, 4u, 0ULL);
    comm->loss_evicted_mask = 0u;
    comm->has_nonuniform_weights = swrr_ring_update(&comm->swrr_ring, 0u, 0x1u, &comm->loss_evicted_mask, 0u, false);
    vxfec_tx_slot_t *req = &comm->tx_pool[0];
    memset(req, 0, sizeof(*req));
    req->comm = comm;
    req->msg_seq = 1u;
    req->tx_qp_pkts[0] = 1u;
    req->tx_qp_pkts[1] = 20u;
    req->tx_qp_pkts[2] = 20u;
    req->tx_qp_pkts[3] = 20u;
    uint16_t rx_round1[4] = {1u, 18u, 20u, 20u};
    apply_port_feedback(req, 0u, rx_round1, sizeof(rx_round1), true, 1u);
    ok = ok && (comm->swrr_ring.w[0] == 2u);

    /* Losing a new repair after a clean report on port 2 must still reduce its weight. */
    req->tx_qp_pkts[2]++;
    uint16_t rx_round2[4] = {1u, 18u, 20u, 20u};
    apply_port_feedback(req, 0u, rx_round2, sizeof(rx_round2), true, 1u);
    ok &= comm->swrr_ring.w[2] == 1u && !comm->port_health[2].dead_streak;
    /* final PKT_DONE with any_pkt_lost=true and same sent_0=1 must also not re-credit port 0 */
    apply_port_feedback(req, 0u, rx_round2, sizeof(rx_round2), true, 1u);
    ok = ok && (comm->swrr_ring.w[0] == 2u);

    /* sending and delivering a genuine second probe on port 0 advances w[0] to 3 */
    req->tx_qp_pkts[0] = 2u;
    uint16_t rx_round3[4] = {2u, 18u, 20u, 20u};
    apply_port_feedback(req, 0u, rx_round3, sizeof(rx_round3), true, 1u);
    ok = ok && (comm->swrr_ring.w[0] == 3u);

    close_loopback_udp_pair(tx_fds, rx_fds);
    free(comm);
    return ok;
}

/* 1) standing-overflow cut must not unsigned-underflow qdelay_ns - target_qdelay_ns */
static bool check_pacer_standing_overflow(void)
{
    bool ok = true;
    harq_pacer_t p;
    harq_pacer_init(&p, 1000000ULL, 4096ULL, 4000000ULL, 1000000ULL, 1000000000ULL, 1000000ULL, 1000000ULL);
    p.min_rtt_ns = 2500000ULL;
    p.last_cut_ns = 0u;
    bool cut = harq_pacer_on_ack_mp(&p, 65536ULL, 2500000ULL, 100u, 0u, false, true, 10000000ULL);
    /* cut_sev should be 0.40 (factor=0.80 => cwnd=800000), never 0.80 (cwnd=600000) from uint64 underflow */
    if (!cut || p.cut_sev > 0.45 || p.cwnd_bytes != 800000ULL) {
        fprintf(stderr, "FAIL[1]: cut=%d cut_sev=%.3f cwnd=%lu\n", cut, p.cut_sev, (unsigned long)p.cwnd_bytes);
        ok = false;
    }
    return ok;
}

/* 2) single-port congestion classification requires heavy loss or sustained loss_ewma */
static bool check_single_port_congestion(void)
{
    bool ok = true;
    vxfec_send_comm_t *comm = calloc(1, sizeof(*comm));
    if (!comm)
        return false;
    comm->num_ports = 1u;
    vxfec_tx_slot_t *req = &comm->tx_pool[0];
    req->comm = comm;
    req->K = 128u;
    req->tx_qp_pkts[0] = 128u;
    tx_port_feedback_t fb = tx_parse_port_feedback(req, NULL, 0u);
    bool is_ecmp = true, is_glob = true;
    tx_classify_port_congestion(req, 0u, &fb, true, 1u, 1u, &is_ecmp, &is_glob);
    if (is_ecmp || is_glob) {
        fprintf(stderr, "FAIL[2a]: is_ecmp=%d is_glob=%d\n", is_ecmp, is_glob);
        ok = false;
    }
    tx_classify_port_congestion(req, 0u, &fb, true, 16u, 1u, &is_ecmp, &is_glob);
    if (is_ecmp || !is_glob) {
        fprintf(stderr, "FAIL[2b]: is_ecmp=%d is_glob=%d\n", is_ecmp, is_glob);
        ok = false;
    }
    comm->loss_ewma = 0.12;
    tx_classify_port_congestion(req, 0u, &fb, true, 1u, 1u, &is_ecmp, &is_glob);
    if (is_ecmp || !is_glob) {
        fprintf(stderr, "FAIL[2c]: is_ecmp=%d is_glob=%d\n", is_ecmp, is_glob);
        ok = false;
    }
    free(comm);
    return ok;
}

/* 3) each per-port delay observation applies at most once per generation */
static bool check_delay_credit(void)
{
    bool ok = true;
    vxfec_send_comm_t *comm = calloc(1, sizeof(*comm));
    if (!comm)
        return false;
    comm->num_ports = 4u;
    swrr_ring_init(&comm->swrr_ring, 4u, 0ULL);
    vxfec_tx_slot_t *req = &comm->tx_pool[0];
    req->comm = comm;
    req->msg_seq = 1u;
    for (uint32_t p = 0; p < comm->num_ports; p++)
        req->tx_qp_pkts[p] = 1u;
    for (int i = 0; i < 4; i++)
        tx_update_ecn_delay_port_weights(req, 0u, 0u, 0x1u, NULL);
    if (comm->swrr_ring.w[0] != 8u) {
        fprintf(stderr, "FAIL[3a]: w[0]=%u\n", comm->swrr_ring.w[0]);
        ok = false;
    }
    swrr_ring_init(&comm->swrr_ring, 4u, 0ULL);
    req->win_delay_port_mask = 0u;
    for (int i = 0; i < 4; i++)
        apply_port_feedback(req, 0x2u, NULL, 0u, false, 0u);
    if (comm->swrr_ring.w[1] != 8u) {
        fprintf(stderr, "FAIL[3b]: w[1]=%u\n", comm->swrr_ring.w[1]);
        ok = false;
    }

    /* A mirrored SACK can arrive before or after a repair uses an additional port.
     * Neither copy should change weights or grant a clean ACK to port 1. */
    req->tx_qp_pkts[3] = 0u;
    req->win_delay_port_mask = 0u;
    apply_port_feedback(req, 0x7u, NULL, 0u, true, 1u);
    for (uint16_t sent = 0u; sent <= 1u; sent++) {
        req->tx_qp_pkts[3] = sent;
        tx_update_ecn_delay_port_weights(req, 0u, 0u, 0x7u, NULL);
        if (comm->swrr_ring.w[1] != 8u) {
            fprintf(stderr, "FAIL[3c]: duplicate SACK changed w[1]=%u after %u repairs\n", comm->swrr_ring.w[1], sent);
            ok = false;
        }
    }
    free(comm);
    return ok;
}

/* 4) Data feedback alone cannot restore an evicted port. */
static bool check_blackhole_receipt(void)
{
    bool ok = true;
    vxfec_send_comm_t *comm = calloc(1, sizeof(*comm));
    if (!comm)
        return false;
    comm->num_ports = 4u;
    swrr_ring_init(&comm->swrr_ring, 4u, 0ULL);
    comm->blackhole_mask = 0x1u;
    comm->loss_evicted_mask = 0x1u;
    swrr_ring_update_delay(&comm->swrr_ring, 0u, 0u, 0x1u, &comm->loss_evicted_mask, 0u, comm->blackhole_mask, false);
    vxfec_tx_slot_t *req = &comm->tx_pool[0];
    req->comm = comm;
    req->tx_qp_pkts[0] = 1u;
    req->tx_qp_pkts[1] = 20u;
    req->tx_qp_pkts[2] = 20u;
    req->tx_qp_pkts[3] = 20u;
    /* payloadless feedback without per-port RX counts must not revive port 0 */
    apply_port_feedback(req, 0u, NULL, 0u, false, 0u);
    if ((comm->blackhole_mask & 0x1u) == 0u || comm->swrr_ring.w[0] != 0u) {
        fprintf(stderr, "FAIL[4a]: bh=0x%x w[0]=%u\n", comm->blackhole_mask, comm->swrr_ring.w[0]);
        ok = false;
    }
    /* explicit zero receipt on port 0 must not revive port 0 */
    uint16_t rx_zero[4] = {0u, 20u, 20u, 20u};
    apply_port_feedback(req, 0u, rx_zero, sizeof(rx_zero), false, 0u);
    if ((comm->blackhole_mask & 0x1u) == 0u || comm->swrr_ring.w[0] != 0u) {
        fprintf(stderr, "FAIL[4b]: bh=0x%x w[0]=%u\n", comm->blackhole_mask, comm->swrr_ring.w[0]);
        ok = false;
    }
    /* Data receipt alone cannot revive a zero-weight path. */
    uint16_t rx_hit[4] = {1u, 20u, 20u, 20u};
    apply_port_feedback(req, 0u, rx_hit, sizeof(rx_hit), false, 0u);
    if ((comm->blackhole_mask & 0x1u) == 0u || comm->swrr_ring.w[0] != 0u) {
        fprintf(stderr, "FAIL[4c]: bh=0x%x w[0]=%u\n", comm->blackhole_mask, comm->swrr_ring.w[0]);
        ok = false;
    }
    free(comm);
    return ok;
}

/* 5) arrival skew uses proven transmit order, survives fast tail, and ignores poll stalls */
static bool check_arrival_skew(void)
{
    bool ok = true;
    vxfec_recv_comm_t *comm = calloc(1, sizeof(*comm));
    uint8_t *bm = calloc(128u, 1u);
    if (!comm || !bm) {
        free(bm);
        free(comm);
        return false;
    }
    comm->num_ports = 4u;
    vxfec_rx_slot_t *slot = &comm->slots[0];
    slot->active = true;
    slot->K = 1024u;
    slot->sys_bitmap = bm;
    rx_note_sys_batch(slot, 0u, false);

    /* intra-batch and straddling adjacent buckets (gap < 512) must not trigger skew */
    comm->prev_rx_poll_ns = 10000000ULL;
    rx_record_port_arrival_skew(comm, slot, 0u, 600u, 10000000ULL);
    comm->prev_rx_poll_ns = 12000000ULL;
    rx_record_port_arrival_skew(comm, slot, 1u, 500u, 12000000ULL);
    if (slot->delay_port_mask != 0u) {
        fprintf(stderr, "FAIL[5a]: mask=0x%x\n", slot->delay_port_mask);
        ok = false;
    }

    /* proven cross-batch order (bucket 3 vs bucket 0, min gap 513 > 511) must flag delayed port 2 */
    comm->prev_rx_poll_ns = 10000000ULL;
    rx_record_port_arrival_skew(comm, slot, 0u, 780u, 10000000ULL);
    comm->prev_rx_poll_ns = 12500000ULL;
    rx_record_port_arrival_skew(comm, slot, 2u, 5u, 12500000ULL);
    if ((slot->delay_port_mask & (1u << 2u)) == 0u) {
        fprintf(stderr, "FAIL[5b]: mask=0x%x\n", slot->delay_port_mask);
        ok = false;
    }

    /* post-tail initial-flight arrival: poll gap ignored, real wire lag detected, retx ignored */
    memset(slot, 0, sizeof(*slot));
    slot->active = true;
    slot->K = 128u;
    slot->sys_bitmap = bm;
    slot->tail_seen = true;
    slot->tail_seen_ns = 10000000ULL;
    comm->prev_rx_poll_ns = 10000000ULL;
    rx_record_port_arrival_skew(comm, slot, 1u, 10u, 15000000ULL);
    if (slot->delay_port_mask != 0u) {
        fprintf(stderr, "FAIL[5c]: mask=0x%x\n", slot->delay_port_mask);
        ok = false;
    }
    comm->prev_rx_poll_ns = 12500000ULL;
    rx_record_port_arrival_skew(comm, slot, 1u, 10u, 12500000ULL);
    if ((slot->delay_port_mask & (1u << 1u)) == 0u) {
        fprintf(stderr, "FAIL[5d]: mask=0x%x\n", slot->delay_port_mask);
        ok = false;
    }
    slot->sys_retx_requested = true;
    comm->prev_rx_poll_ns = 16000000ULL;
    rx_record_port_arrival_skew(comm, slot, 3u, 11u, 16000000ULL);
    if ((slot->delay_port_mask & (1u << 3u)) != 0u) {
        fprintf(stderr, "FAIL[5e]: mask=0x%x\n", slot->delay_port_mask);
        ok = false;
    }

    free(bm);
    free(comm);
    return ok;
}

/* 6) stateless path probes: short transfers, progress-timed failover, no slot/staging/symbol side effects */
static bool check_path_probes(void)
{
    bool ok = true;
    vxfec_send_comm_t *comm = calloc(1, sizeof(*comm));
    vxfec_recv_comm_t *rcomm = calloc(1, sizeof(*rcomm));
    if (!comm || !rcomm) {
        free(rcomm);
        free(comm);
        return false;
    }
    int tx_fds[4], rx_fds[4];
    if (!open_loopback_udp_pair(tx_fds, rx_fds, comm->peer_data)) {
        close_loopback_udp_pair(tx_fds, rx_fds);
        free(rcomm);
        free(comm);
        return false;
    }
    int ctrl_tx_fd = socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    int ctrl_rx_fd = socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    struct sockaddr_in ctrl_addr = {.sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK), .sin_port = 0};
    socklen_t clen = sizeof(ctrl_addr);
    if (ctrl_tx_fd < 0 || ctrl_rx_fd < 0 || bind(ctrl_rx_fd, (const struct sockaddr *)&ctrl_addr, sizeof(ctrl_addr)) != 0 ||
        getsockname(ctrl_rx_fd, (struct sockaddr *)&ctrl_addr, &clen) != 0) {
        if (ctrl_tx_fd >= 0)
            close(ctrl_tx_fd);
        if (ctrl_rx_fd >= 0)
            close(ctrl_rx_fd);
        close_loopback_udp_pair(tx_fds, rx_fds);
        free(rcomm);
        free(comm);
        return false;
    }

    comm->ctrl_fd = ctrl_rx_fd;
    comm->cookie = 0x55aa7788u;
    comm->num_ports = 4u;
    comm->cfg_epoch = vxf_sim_epoch();
    swrr_ring_init(&comm->swrr_ring, 4u, 0ULL);
    for (int i = 0; i < 4; i++) {
        comm->fds[i] = tx_fds[i];
        rcomm->fds[i] = rx_fds[i];
    }

    /* without negotiated VXFEC_HELLO_PATH_PROBE, dead port stays on w=1 probe floor (never evicted to w=0) */
    vxfec_tx_slot_t *req = &comm->tx_pool[0];
    req->comm = comm;
    req->in_use = true;
    req->msg_seq = 3u;
    req->tx_qp_pkts[0] = 4u;
    req->tx_qp_pkts[1] = 20u;
    req->tx_qp_pkts[2] = 20u;
    req->tx_qp_pkts[3] = 20u;
    comm->port_health[0] = (vxfec_port_health_t){.dead_streak = 2u, .dead_seq = 2u, .prior_dead_seq = 1u};
    uint16_t rx_dead0[4] = {0u, 20u, 20u, 20u};
    apply_port_feedback(req, 0u, rx_dead0, sizeof(rx_dead0), true, 1u);
    if (comm->blackhole_mask != 0u || comm->swrr_ring.w[0] != 1u) {
        fprintf(stderr, "FAIL[6neg0]: unnegotiated peer evicted port 0 (bh=0x%x w0=%u)\n", comm->blackhole_mask,
                comm->swrr_ring.w[0]);
        ok = false;
    }
    /* once VXFEC_HELLO_PATH_PROBE is negotiated, port 0 evicts to w=0 with a nonzero eviction epoch */
    comm->features = VXFEC_LOCAL_FEATURES;
    req->msg_seq++;
    req->win_qp_lost[0] = 0u;
    apply_port_feedback(req, 0u, rx_dead0, sizeof(rx_dead0), true, 1u);
    if (comm->blackhole_mask != 0x1u || comm->swrr_ring.w[0] != 0u || comm->port_health[0].epoch == 0u) {
        fprintf(stderr, "FAIL[6neg1]: negotiated peer failed eviction (bh=0x%x w0=%u ep=%u)\n", comm->blackhole_mask,
                comm->swrr_ring.w[0], comm->port_health[0].epoch);
        ok = false;
    }

    rcomm->ctrl_fd = ctrl_tx_fd;
    rcomm->peer_ctrl = ctrl_addr;
    rcomm->cookie = comm->cookie;
    rcomm->num_ports = 4u;
    vxfec_rx_req_t *rreq = &rcomm->rx_pool[0];
    rreq->in_use = true;
    rreq->tag = 99u;
    rreq->expected_tag_seq = 1u;
    rreq->rdma_cts_sent = true;

    /* zero-byte send path emits PKT_PATH_PROBE without inflating repair or UDP payload stats */
    memset(req, 0, sizeof(*req));
    req->comm = comm;
    req->in_use = true;
    req->wire_active = true;
    req->total_bytes = 0u;
    req->K = 1u;
    req->sym_T = 0u;
    req->msg_seq = 42u;
    req->tag = 99u;
    req->tag_seq = 1u;
    comm->active_tx_mask = 1ULL;
    comm->bh_probe_gen_seq = 3u;
    uint64_t pro_before = atomic_load_explicit(&vxf_st_tx_proactive_rep_pkts, memory_order_relaxed);
    uint64_t udp_before = atomic_load_explicit(&vxf_st_tx_udp_payload_pkts, memory_order_relaxed);
    (void)tx_drain_paced(comm, mono_ns());
    uint64_t pro_after = atomic_load_explicit(&vxf_st_tx_proactive_rep_pkts, memory_order_relaxed);
    uint64_t udp_after = atomic_load_explicit(&vxf_st_tx_udp_payload_pkts, memory_order_relaxed);
    if (udp_after != udp_before) {
        fprintf(stderr, "FAIL[6udpstat]: path probe incremented tx_udp_payload_pkts (%lu -> %lu)\n", (unsigned long)udp_before,
                (unsigned long)udp_after);
        ok = false;
    }
    if (pro_after != pro_before) {
        fprintf(stderr, "FAIL[6stat]: path probe incremented proactive_rep_pkts (%lu -> %lu)\n", (unsigned long)pro_before,
                (unsigned long)pro_after);
        ok = false;
    }
    uint8_t buf[256];
    ssize_t n = recv(rx_fds[0], buf, sizeof(buf), MSG_DONTWAIT);
    vxfec_wire_hdr_t phdr;
    if (n != (ssize_t)sizeof(vxfec_wire_hdr_t)) {
        fprintf(stderr, "FAIL[6a]: zero-byte tx_drain_paced probe n=%zd\n", n);
        ok = false;
    } else {
        memcpy(&phdr, buf, sizeof(phdr));
        if (phdr.pkt_type != PKT_PATH_PROBE || phdr.sym_len != 0u || phdr.msg_seq != comm->port_health[0].epoch ||
            req->tx_qp_pkts[0] != 0u) {
            fprintf(stderr, "FAIL[6b]: type=%u sym_len=%u ep=%u/%u tx_qp_pkts=%u\n", phdr.pkt_type, phdr.sym_len, phdr.msg_seq,
                    comm->port_health[0].epoch, req->tx_qp_pkts[0]);
            ok = false;
        }
        /* early probe on RX must not create a slot, allocate staging, or complete symbol 0 */
        rx_process_wire_pkt(rcomm, 0u, buf, (size_t)n, false, mono_ns());
        if (rcomm->active_slot_mask[0] != 0ULL) {
            fprintf(stderr, "FAIL[6c]: path probe created rx slot mask=0x%llx\n", (unsigned long long)rcomm->active_slot_mask[0]);
            ok = false;
        }
        /* subsequent PKT_RDMA_GEN still gets clean direct_vram=true */
        vxfec_wire_hdr_t ghdr = {
            .magic = VXFEC_NET_MAGIC,
            .cookie = comm->cookie,
            .pkt_type = PKT_RDMA_GEN,
            .flags = WIRE_FLAG_RS_CAUCHY8 | WIRE_FLAG_RDMA_VRAM,
            .msg_seq = 42u,
            .tag_seq = 1u,
            .tag = 99u,
            .total_bytes = 512u,
            .K = 8u,
            .sym_T = 64u,
        };
        rx_process_wire_pkt(rcomm, 0u, (const uint8_t *)&ghdr, sizeof(ghdr), false, mono_ns());
        if (!rcomm->slots[0].active || !rcomm->slots[0].direct_vram || rcomm->slots[0].sys_stage != NULL ||
            rcomm->slots[0].rx_sys_cnt != 0u) {
            fprintf(stderr, "FAIL[6d]: direct_vram=%d stage=%p rx_sys=%u\n", rcomm->slots[0].direct_vram,
                    (void *)rcomm->slots[0].sys_stage, rcomm->slots[0].rx_sys_cnt);
            ok = false;
        }
    }
    /* drain any data/tail packets from the zero-byte send on ports 1..3 */
    for (int p = 1; p < 4; p++)
        (void)drain_fd_pkts(rx_fds[p]);

    /* passive UDP receive on port 2 must preserve ingress port 2 in PKT_PATH_PROBE_ACK */
    {
        vxfec_wire_hdr_t p2hdr = {
            .magic = VXFEC_NET_MAGIC,
            .cookie = comm->cookie,
            .pkt_type = PKT_PATH_PROBE,
            .msg_seq = 77u,
            .esi = 2u,
        };
        /* drain prior port-0 probe ACK before sending port-2 probe */
        uint8_t ack0_buf[128];
        ssize_t ack0_n = recv(ctrl_rx_fd, ack0_buf, sizeof(ack0_buf), MSG_DONTWAIT);
        if (ack0_n < (ssize_t)sizeof(vxfec_ctrl_pkt_t)) {
            fprintf(stderr, "FAIL[6e]: missing port-0 PKT_PATH_PROBE_ACK (n=%zd)\n", ack0_n);
            ok = false;
        }
        (void)sendto(tx_fds[2], &p2hdr, sizeof(p2hdr), 0, (const struct sockaddr *)&comm->peer_data[2], sizeof(comm->peer_data[2]));
        vxf_rx_bg_peek_data_ports(rcomm);
        vxfec_ctrl_pkt_t p2ack = {0};
        ssize_t p2n = recv(ctrl_rx_fd, &p2ack, sizeof(p2ack), MSG_DONTWAIT);
        if (p2n < (ssize_t)sizeof(p2ack) || p2ack.pkt_type != PKT_PATH_PROBE_ACK || p2ack.ecn_port_mask != (1u << 2u) ||
            p2ack.msg_seq != 77u || p2ack.esi != 2u) {
            fprintf(stderr, "FAIL[6pass]: p2n=%zd type=%u mask=0x%x ep=%u\n", p2n, p2ack.pkt_type, p2ack.ecn_port_mask,
                    p2ack.msg_seq);
            ok = false;
        }

        /* progress-timed failover probe fires even when last_tail_ns was just reset by recovery traffic */
        uint64_t now = mono_ns();
        uint64_t rto = tx_tail_rto_ns(comm);
        req->wire_active = true;
        req->done = false;
        req->initial_tail_sent = true;
        req->last_tail_ns = now;
        comm->active_tx_mask = 1ULL;
        comm->last_rx_progress_ns = (now > 2u * rto) ? (now - 2u * rto) : 1u;
        comm->last_bh_probe_ns = (now > 2u * rto) ? (now - 2u * rto) : 1u;
        (void)vxf_progress_send_comm(comm);
        ssize_t fn = recv(rx_fds[0], buf, sizeof(buf), MSG_DONTWAIT);
        if (fn != (ssize_t)sizeof(vxfec_wire_hdr_t)) {
            fprintf(stderr, "FAIL[6f]: progress-timed failover probe did not fire (fn=%zd)\n", fn);
            ok = false;
        }

        /* stale PKT_PATH_PROBE_ACK from a prior eviction epoch must not revive a re-evicted port */
        if (ack0_n >= (ssize_t)sizeof(vxfec_ctrl_pkt_t)) {
            uint32_t new_ep = next_non_zero_seq(&comm->next_bh_epoch);
            comm->port_health[0].epoch = new_ep;
            (void)sendto(ctrl_tx_fd, ack0_buf, (size_t)ack0_n, 0, (const struct sockaddr *)&ctrl_addr, sizeof(ctrl_addr));
            (void)vxf_progress_send_comm(comm);
            if ((comm->blackhole_mask & 0x1u) == 0u || comm->swrr_ring.w[0] != 0u) {
                fprintf(stderr, "FAIL[6stale]: stale ACK revived port 0 (bh=0x%x w0=%u)\n", comm->blackhole_mask,
                        comm->swrr_ring.w[0]);
                ok = false;
            }
            /* Both the echoed port and the ingress port must match the current probe. */
            vxfec_ctrl_pkt_t fresh_ack;
            memcpy(&fresh_ack, ack0_buf, sizeof(fresh_ack));
            fresh_ack.msg_seq = new_ep;
            fresh_ack.esi = 1u;
            (void)sendto(ctrl_tx_fd, &fresh_ack, sizeof(fresh_ack), 0, (const struct sockaddr *)&ctrl_addr, sizeof(ctrl_addr));
            (void)vxf_progress_send_comm(comm);
            if (!(comm->blackhole_mask & 1u)) {
                fprintf(stderr, "FAIL[6alias]: mismatched echo revived port 0\n");
                ok = false;
            }
            fresh_ack.esi = 0u;
            fresh_ack.ecn_port_mask = 2u;
            (void)sendto(ctrl_tx_fd, &fresh_ack, sizeof(fresh_ack), 0, (const struct sockaddr *)&ctrl_addr, sizeof(ctrl_addr));
            (void)vxf_progress_send_comm(comm);
            if (!(comm->blackhole_mask & 1u)) {
                fprintf(stderr, "FAIL[6ingress]: mismatched ingress revived port 0\n");
                ok = false;
            }
            fresh_ack.ecn_port_mask = 1u;
            (void)sendto(ctrl_tx_fd, &fresh_ack, sizeof(fresh_ack), 0, (const struct sockaddr *)&ctrl_addr, sizeof(ctrl_addr));
            (void)vxf_progress_send_comm(comm);
            if ((comm->blackhole_mask & 0x1u) != 0u || comm->swrr_ring.w[0] != 1u) {
                fprintf(stderr, "FAIL[6g]: fresh PKT_PATH_PROBE_ACK did not revive port 0 (bh=0x%x w0=%u)\n", comm->blackhole_mask,
                        comm->swrr_ring.w[0]);
                ok = false;
            }
        }
    }

    close(ctrl_tx_fd);
    close(ctrl_rx_fd);
    close_loopback_udp_pair(tx_fds, rx_fds);
    free(comm->tx_udp);
    free(rcomm);
    free(comm);
    return ok;
}

/* 7) single-port IR loss excludes ir_slack and includes losses absorbed by received proactive repairs */
static bool check_single_port_ir_loss(void)
{
    bool ok = true;
    vxfec_send_comm_t *comm = calloc(1, sizeof(*comm));
    if (!comm)
        return false;
    comm->num_ports = 1u;
    vxfec_tx_slot_t *req = &comm->tx_pool[0];
    req->comm = comm;
    req->K = 32u;
    uint32_t slack = wire_flags_ir_slack(WIRE_FLAG_RQ_GF2, req->K);
    uint32_t single_drop_ir = 1u + slack;
    uint32_t est_single = (single_drop_ir > slack) ? (single_drop_ir - slack) : 1u;
    tx_port_feedback_t fb = tx_parse_port_feedback(req, NULL, 0u);
    bool is_ecmp = false, is_glob = true;
    tx_classify_port_congestion(req, 0u, &fb, true, est_single, 1u, &is_ecmp, &is_glob);
    if (is_glob || slack == 0u) {
        fprintf(stderr, "FAIL[7a]: slack=%u est=%u is_glob=%d\n", slack, est_single, is_glob);
        ok = false;
    }
    /* K=128 + 10 proactive repairs sent, 12 dropped (rx_pkts=126) => ir_need=2 but rx_deficit=12 => heavy loss */
    req->K = 128u;
    req->tx_sys_cursor = 128u;
    req->tx_proactive_cursor = 10u;
    uint32_t ir_need = 2u;
    uint32_t tx_init = req->tx_sys_cursor + req->tx_proactive_cursor;
    uint32_t rx_pkts = 126u;
    uint32_t rx_deficit = (rx_pkts > 0u && tx_init > rx_pkts) ? (tx_init - rx_pkts) : 0u;
    uint32_t est_rep = (rx_deficit > ir_need) ? rx_deficit : ir_need;
    tx_classify_port_congestion(req, 0u, &fb, true, est_rep, 1u, &is_ecmp, &is_glob);
    if (est_rep != 12u || !is_glob) {
        fprintf(stderr, "FAIL[7b]: est_rep=%u is_glob=%d\n", est_rep, is_glob);
        ok = false;
    }
    free(comm);
    return ok;
}

#if VXFEC_ENABLE_SIM
/* 8) Fixed link delay and generic loss apply across ports. */
static bool check_link_sim(void)
{
    vxfec_nccl_set_link_delay_ns(123000ULL);
    bool delay_ok = vxf_sim_delay_ns() == 123000ULL && vxf_sim_port_delay_ns(1u) == 123000ULL;
    vxfec_nccl_set_link_delay_ns(0u);

    vxfec_nccl_set_fault_injection(1000000u, 1u, false);
    bool dropped = vxf_sim_should_drop_port_data(0u);
    vxfec_nccl_set_fault_injection(0u, 1u, false);
    if (!delay_ok || !dropped || vxf_sim_delay_ns() != 0u || vxf_sim_should_drop_port_data(0u)) {
        fputs("FAIL[8]: fixed delay or fault injection did not apply and clear as expected\n", stderr);
        return false;
    }
    return true;
}
#endif

/* 9) 64-packet sub-batch precedence detects K=256 mid-flight skew while preserving wide-batch guard */
static bool check_subbatch_skew(void)
{
    bool ok = true;
    vxfec_recv_comm_t *comm = calloc(1, sizeof(*comm));
    if (!comm)
        return false;
    comm->num_ports = 4u;
    vxfec_rx_slot_t *slot = &comm->slots[0];
    slot->active = true;
    slot->K = 256u;
    slot->sys_bitmap = slot->inline_bitmap;
    rx_note_sys_batch(slot, WIRE_FLAG_SUBBATCH64, false);

    /* intra-subbatch gap (< 64 ESIs, bucket 1 vs bucket 0) must NOT trigger skew */
    comm->prev_rx_poll_ns = 10000000ULL;
    rx_record_port_arrival_skew(comm, slot, 0u, 55u, 10000000ULL);
    comm->prev_rx_poll_ns = 12500000ULL;
    rx_record_port_arrival_skew(comm, slot, 2u, 5u, 12500000ULL);
    if (slot->delay_port_mask != 0u) {
        fprintf(stderr, "FAIL[9a]: intra-subbatch64 false skew mask=0x%x\n", slot->delay_port_mask);
        ok = false;
    }

    /* cross-subbatch gap (>= 3*32 ESIs, bucket 3 vs bucket 0) MUST flag port 2 */
    comm->prev_rx_poll_ns = 10000000ULL;
    rx_record_port_arrival_skew(comm, slot, 0u, 100u, 10000000ULL);
    comm->prev_rx_poll_ns = 12500000ULL;
    rx_record_port_arrival_skew(comm, slot, 2u, 5u, 12500000ULL);
    if ((slot->delay_port_mask & (1u << 2u)) == 0u) {
        fprintf(stderr, "FAIL[9b]: cross-subbatch64 missed skew mask=0x%x\n", slot->delay_port_mask);
        ok = false;
    }

    /* A wide batch resets the old bucket geometry. Later narrow batches cannot shrink the bound. */
    memset(slot, 0, sizeof(*slot));
    slot->active = true;
    slot->K = 256u;
    slot->sys_bitmap = slot->inline_bitmap;
    rx_note_sys_batch(slot, WIRE_FLAG_SUBBATCH64, false);
    rx_record_port_arrival_skew(comm, slot, 0u, 100u, 10000000ULL);
    rx_note_sys_batch(slot, 0u, false);
    rx_note_sys_batch(slot, WIRE_FLAG_SUBBATCH64, false);
    ok &= slot->skew_batch_pkts == VXFEC_UDP_SYS_TX_BATCH && !slot->skew_bucket_rx_ns[3];
    comm->prev_rx_poll_ns = 10000000ULL;
    rx_record_port_arrival_skew(comm, slot, 0u, 100u, 10000000ULL);
    comm->prev_rx_poll_ns = 12500000ULL;
    rx_record_port_arrival_skew(comm, slot, 2u, 5u, 12500000ULL);
    if (slot->delay_port_mask != 0u) {
        fprintf(stderr, "FAIL[9c]: wide-batch guard broken mask=0x%x\n", slot->delay_port_mask);
        ok = false;
    }
    free(comm);
    return ok;
}

/* The generation header has to establish the order bound before early RDMA writes are replayed. */
static bool check_rdma_skew_batch(bool advertised)
{
    vxfec_recv_comm_t *comm = calloc(1, sizeof(*comm));
    if (!comm)
        return false;
    comm->num_ports = 4u;
    comm->cookie = 99u;
    memset(comm->msg_seq_hash, -1, sizeof(comm->msg_seq_hash));
    vxfec_rx_req_t *req = &comm->rx_pool[0];
    *req = (vxfec_rx_req_t){.in_use = true, .rdma_cts_sent = true, .cts_token = 1u, .expected_tag_seq = 1u, .max_size = 512};
    memset(req->gen_to_slot, -1, sizeof(req->gen_to_slot));
    vxfec_wire_hdr_t gen = {
        .magic = VXFEC_NET_MAGIC,
        .cookie = comm->cookie,
        .pkt_type = PKT_RDMA_GEN,
        .flags = WIRE_FLAG_RS_CAUCHY8 | WIRE_FLAG_RDMA_VRAM | (advertised ? WIRE_FLAG_SUBBATCH64 : 0u),
        .msg_seq = 1u,
        .tag_seq = 1u,
        .total_bytes = 512u,
        .K = 128u,
        .sym_T = 4u,
    };
    comm->prev_rx_poll_ns = 1000000ULL;
    rx_process_rdma_imm(comm, 0u, pack_rdma_imm(false, 0u, 1u, false, 0u, 100u), 1000000ULL);
    rx_process_wire_pkt(comm, 0u, (const uint8_t *)&gen, sizeof(gen), false, 1000000ULL);
    comm->prev_rx_poll_ns = 3500000ULL;
    rx_process_rdma_imm(comm, 2u, pack_rdma_imm(false, 0u, 1u, false, 0u, 5u), 3500000ULL);
    vxfec_rx_slot_t *slot = &comm->slots[0];
    bool ok = slot->rx_sys_cnt == 2u && slot->delay_port_mask == (advertised ? 4u : 0u);
    if (!ok)
        fprintf(stderr, "FAIL: RDMA batch advertised=%d count=%u delay_mask=0x%x\n", advertised, slot->rx_sys_cnt,
                slot->delay_port_mask);
    vxf_reset_rx_slot(comm, slot);
    free(req->early_rdma_syms);
    free(comm);
    return ok;
}

/* 10) post-PKT_DONE late-arrival port-lag attribution, deduplication, RDMA token survival, and loss_ewma reconciliation */
static bool check_late_original_feedback(void)
{
    bool ok = true;
    vxfec_send_comm_t *comm = calloc(1, sizeof(*comm));
    vxfec_recv_comm_t *rcomm = calloc(1, sizeof(*rcomm));
    if (!comm || !rcomm) {
        free(rcomm);
        free(comm);
        return false;
    }
    int ctrl_tx_fd = socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    int ctrl_rx_fd = socket(AF_INET, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    struct sockaddr_in ctrl_addr = {.sin_family = AF_INET, .sin_addr.s_addr = htonl(INADDR_LOOPBACK), .sin_port = 0};
    socklen_t clen = sizeof(ctrl_addr);
    if (ctrl_tx_fd < 0 || ctrl_rx_fd < 0 || bind(ctrl_rx_fd, (const struct sockaddr *)&ctrl_addr, sizeof(ctrl_addr)) != 0 ||
        getsockname(ctrl_rx_fd, (struct sockaddr *)&ctrl_addr, &clen) != 0) {
        if (ctrl_tx_fd >= 0)
            close(ctrl_tx_fd);
        if (ctrl_rx_fd >= 0)
            close(ctrl_rx_fd);
        free(rcomm);
        free(comm);
        return false;
    }

    comm->ctrl_fd = ctrl_rx_fd;
    comm->cookie = 0x778899aau;
    comm->num_ports = 4u;
    comm->features = VXFEC_VERBS_FEATURES;
    comm->cfg_epoch = vxf_sim_epoch();
    harq_pacer_init(&comm->pacer, 1024 * 1024, 32 * 1024, 4 * 1024 * 1024, 25000000ULL, 500000000ULL, 1000000ULL, 1000ULL);
    swrr_ring_init(&comm->swrr_ring, 4u, 0ULL);
    uint16_t init_w2 = comm->swrr_ring.w[2];

    rcomm->ctrl_fd = ctrl_tx_fd;
    rcomm->peer_ctrl = ctrl_addr;
    rcomm->cookie = comm->cookie;
    rcomm->num_ports = 4u;
    rcomm->features = VXFEC_VERBS_FEATURES;
    rcomm->peer_srtt_ns = 300000ULL;

    /* active TX generation msg_seq=101 (K=128) completes via proactive RS8 parity with 2 delayed ESIs (17, 91) */
    vxfec_tx_slot_t *treq = &comm->tx_pool[0];
    treq->comm = comm;
    treq->slot_idx = 0u;
    treq->in_use = true;
    treq->wire_active = true;
    treq->msg_seq = 101u;
    treq->tag = 11u;
    treq->tag_seq = 1u;
    treq->K = 128u;
    treq->sym_T = 64u;
    treq->total_bytes = 128u * 64u;
    for (uint32_t q = 0u; q < comm->num_ports; q++)
        treq->tx_qp_pkts[q] = 32u;
    comm->active_tx_mask = 1ULL;
    memset(comm->tx_seq_hash, -1, sizeof(comm->tx_seq_hash));
    tx_hash_insert(comm, 0u, 101u);

    vxfec_rx_req_t bound = {.rdma_cts_sent = true, .cts_token = 1u};
    vxfec_rx_slot_t slot = {.K = 128u, .msg_seq = 101u, .tag = 11u, .bound_req = &bound, .first_proactive_rx_ns = 10000000ULL};
    slot.sys_bitmap = slot.inline_bitmap;
    memset(slot.sys_bitmap, 0xff, sizeof(slot.inline_bitmap));
    slot.fec_repaired_bitmap = slot.inline_fec_bitmap;
    slot.fec_repaired_bitmap[17u >> 3u] = 1u << (17u & 7u);
    slot.fec_repaired_bitmap[91u >> 3u] = 1u << (91u & 7u);
    rx_record_done(rcomm, slot.msg_seq, (vxfec_done_stats_t){.K = slot.K, .lost = 2u, .rx_pkts = slot.K}, false);
    rx_cache_missing_sys(rcomm, &slot, true);

    vxfec_ctrl_pkt_t done0 = {
        .magic = VXFEC_NET_MAGIC,
        .cookie = comm->cookie,
        .pkt_type = PKT_DONE,
        .msg_seq = 101u,
        .tag = 11u,
        .K = 128u,
        .rx_pkts = 128u,
        .esi = 2u,
    };
    (void)sendto(ctrl_tx_fd, &done0, sizeof(done0), 0, (const struct sockaddr *)&ctrl_addr, sizeof(ctrl_addr));
    (void)vxf_progress_send_comm(comm);
    if (!treq->done || comm->loss_ewma < 0.015 || comm->loss_ewma > 0.016 || comm->has_nonuniform_weights) {
        fprintf(stderr, "FAIL[10a]: done=%d loss_ewma=%g nonunif=%d\n", treq->done, comm->loss_ewma, comm->has_nonuniform_weights);
        ok = false;
    }

    /* duplicate arrival of esi=10 (already present before PKT_DONE) must NOT blame port 1 or alter loss_ewma */
    uint8_t dpkt[sizeof(vxfec_wire_hdr_t) + 64u] = {0};
    vxfec_wire_hdr_t dh = {
        .magic = VXFEC_NET_MAGIC,
        .cookie = comm->cookie,
        .pkt_type = PKT_DATA,
        .flags = WIRE_FLAG_RS_CAUCHY8 | WIRE_FLAG_SUBBATCH64,
        .sym_len = 64u,
        .msg_seq = 101u,
        .tag_seq = 1u,
        .tag = 11u,
        .total_bytes = 128u * 64u,
        .K = 128u,
        .sym_T = 64u,
        .esi = 10u,
    };
    memcpy(dpkt, &dh, sizeof(dh));
    rcomm->prev_rx_poll_ns = 13000000ULL;
    rx_process_wire_pkt(rcomm, 1u, dpkt, sizeof(dpkt), false, 13000000ULL);
    (void)vxf_progress_send_comm(comm);
    if (rcomm->done_stats[101u & (VXFEC_DONE_RING - 1u)].delay_mask != 0u || comm->has_nonuniform_weights ||
        comm->loss_ewma < 0.015) {
        fprintf(stderr, "FAIL[10b]: dup pre-done esi flagged mask=0x%x nonunif=%d ewma=%g\n",
                rcomm->done_stats[101u & (VXFEC_DONE_RING - 1u)].delay_mask, comm->has_nonuniform_weights, comm->loss_ewma);
        ok = false;
    }

    /* genuine late missing esi=17 on port 2 flags port 2 once, clears dead_streak, and halves loss_ewma */
    comm->port_health[2].dead_streak = 2u;
    dh.esi = 17u;
    memcpy(dpkt, &dh, sizeof(dh));
    rcomm->prev_rx_poll_ns = 13000000ULL;
    rx_process_wire_pkt(rcomm, 2u, dpkt, sizeof(dpkt), false, 13000000ULL);
    (void)vxf_progress_send_comm(comm);
    uint16_t halved_w2 = comm->swrr_ring.w[2];
    if (!comm->has_nonuniform_weights || halved_w2 >= init_w2 || comm->port_health[2].dead_streak != 0u ||
        comm->loss_ewma < 0.0075 || comm->loss_ewma > 0.0080) {
        fprintf(stderr, "FAIL[10c]: nonunif=%d w2=%u/%u streak=%u ewma=%g\n", comm->has_nonuniform_weights, halved_w2, init_w2,
                comm->port_health[2].dead_streak, comm->loss_ewma);
        ok = false;
    }

    /* duplicate post-done arrival of esi=17 on port 2 must NOT halve w[2] a second time or reduce loss_ewma */
    rcomm->prev_rx_poll_ns = 14000000ULL;
    rx_process_wire_pkt(rcomm, 2u, dpkt, sizeof(dpkt), false, 14000000ULL);
    (void)vxf_progress_send_comm(comm);
    if (comm->swrr_ring.w[2] != halved_w2 || comm->loss_ewma < 0.0075 || comm->loss_ewma > 0.0080) {
        fprintf(stderr, "FAIL[10d]: duplicate post-done penalized twice w2=%u/%u ewma=%g\n", comm->swrr_ring.w[2], halved_w2,
                comm->loss_ewma);
        ok = false;
    }

    /* reuse rslot=0 with a new cts_token=3, then deliver late RDMA_WRITE_WITH_IMM (token=1, esi=91) on port 2 */
    rcomm->rx_pool[0].in_use = true;
    rcomm->rx_pool[0].done = false;
    rcomm->rx_pool[0].rdma_cts_sent = true;
    rcomm->rx_pool[0].cts_token = 3u;
    uint32_t late_imm = pack_rdma_imm(false, 0u, 1u, false, 0u, 91u);
    rcomm->prev_rx_poll_ns = 14500000ULL;
    rx_process_rdma_imm(rcomm, 2u, late_imm, 14500000ULL);
    (void)vxf_progress_send_comm(comm);
    if (comm->swrr_ring.w[2] != halved_w2 || comm->loss_ewma != 0.0) {
        fprintf(stderr, "FAIL[10e]: late RDMA_WRITE_WITH_IMM w2=%u/%u ewma=%g\n", comm->swrr_ring.w[2], halved_w2, comm->loss_ewma);
        ok = false;
    }

    for (uint32_t ci = 0u; ci < VXFEC_RECENT_DONE_CACHE; ci++)
        free(rcomm->recent_done[ci].missing_heap);
    close(ctrl_tx_fd);
    close(ctrl_rx_fd);
    free(rcomm);
    free(comm);
    return ok;
}

/* 11) RTT-adaptive auto_target_qdelay and rx_skew_thresh_ns preserve explicit VXFEC_NCCL_TARGET_QDELAY_US overrides */
static bool check_adaptive_queue_delay(void)
{
    bool ok = true;
    int64_t saved_qd = atomic_load_explicit(&vxf_cfg_target_qdelay_us, memory_order_relaxed);
    vxfec_recv_comm_t *rcomm = calloc(1, sizeof(*rcomm));
    if (!rcomm)
        return false;

    atomic_store_explicit(&vxf_cfg_target_qdelay_us, -1LL, memory_order_relaxed);
    harq_pacer_t p;
    harq_pacer_init(&p, 1024 * 1024, 32 * 1024, 4 * 1024 * 1024, 25000000ULL, 1250000000ULL, 1000000ULL, 1000ULL);
    p.auto_target_qdelay = true;
    (void)harq_pacer_on_ack_mp(&p, 65536u, 240000ULL, 8u, 0u, false, false, 10000ULL);
    rcomm->peer_srtt_ns = 240000ULL;
    if (p.target_qdelay_ns != 480000ULL || rx_skew_thresh_ns(rcomm) != 250000ULL) {
        fprintf(stderr, "FAIL[11a]: pod target_qd=%lu skew_thresh=%lu\n", (unsigned long)p.target_qdelay_ns,
                (unsigned long)rx_skew_thresh_ns(rcomm));
        ok = false;
    }

    /* low-rate shaped host link (1.2 Gbps = 150 MB/s) floors pacer target_qdelay above 384 KiB ACK-window serialization */
    harq_pacer_t p_low;
    harq_pacer_init(&p_low, 1024 * 1024, 32 * 1024, 4 * 1024 * 1024, 25000000ULL, 150000000ULL, 2500000ULL, 1000ULL);
    p_low.auto_target_qdelay = true;
    (void)harq_pacer_on_ack_mp(&p_low, 65536u, 240000ULL, 8u, 0u, false, false, 10000ULL);
    if (p_low.target_qdelay_ns != 2500000ULL || rx_skew_thresh_ns(rcomm) != 250000ULL) {
        fprintf(stderr, "FAIL[11low]: low-rate target_qd=%lu skew_thresh=%lu\n", (unsigned long)p_low.target_qdelay_ns,
                (unsigned long)rx_skew_thresh_ns(rcomm));
        ok = false;
    }

    /* WAN RTT (3.05 ms) scales up to 2.5 ms target_qdelay and 1.0 ms skew threshold */
    (void)harq_pacer_on_ack_mp(&p, 65536u, 3050000ULL, 8u, 0u, false, false, 20000ULL + HARQ_MIN_RTT_WINDOW_NS);
    rcomm->peer_srtt_ns = 3050000ULL;
    if (p.target_qdelay_ns != 2500000ULL || rx_skew_thresh_ns(rcomm) != 1000000ULL) {
        fprintf(stderr, "FAIL[11b]: wan target_qd=%lu skew_thresh=%lu\n", (unsigned long)p.target_qdelay_ns,
                (unsigned long)rx_skew_thresh_ns(rcomm));
        ok = false;
    }

    /* explicit VXFEC_NCCL_TARGET_QDELAY_US=600 override stays fixed across RTTs */
    atomic_store_explicit(&vxf_cfg_target_qdelay_us, 600LL, memory_order_relaxed);
    harq_pacer_init(&p, 1024 * 1024, 32 * 1024, 4 * 1024 * 1024, 25000000ULL, 500000000ULL, 600000ULL, 1000ULL);
    p.auto_target_qdelay = false;
    (void)harq_pacer_on_ack_mp(&p, 65536u, 240000ULL, 8u, 0u, false, false, 30000ULL);
    if (p.target_qdelay_ns != 600000ULL || rx_skew_thresh_ns(rcomm) != 300000ULL) {
        fprintf(stderr, "FAIL[11c]: override target_qd=%lu skew_thresh=%lu\n", (unsigned long)p.target_qdelay_ns,
                (unsigned long)rx_skew_thresh_ns(rcomm));
        ok = false;
    }

    atomic_store_explicit(&vxf_cfg_target_qdelay_us, saved_qd, memory_order_relaxed);
    free(rcomm);
    return ok;
}

/* 12) direct RDMA repair slot allocation honors target QP (never lands on evicted QPs) */
static bool check_repair_qp_selection(void)
{
    bool ok = true;
    vxfec_send_comm_t *comm = calloc(1, sizeof(*comm));
    if (!comm)
        return false;
    vxfec_tx_slot_t req;
    memset(&req, 0, sizeof(req));
    req.rdma_rep_slots = 16u;
    uint64_t t0 = 1000000ULL;
    uint8_t seen_mask = 0u;
    for (uint32_t i = 0u; i < 4u; i++) {
        uint8_t s = 0xffu;
        if (!tx_alloc_rx_rep_slot_for_qp(comm, &req, 2u, 4u, t0, &s) || (s % 4u) != 2u || s >= 16u) {
            fprintf(stderr, "FAIL[12a]: iter=%u slot=%u\n", i, s);
            ok = false;
            break;
        }
        seen_mask |= (uint8_t)(1u << (s / 4u));
    }
    uint8_t extra = 0u;
    if (seen_mask != 0x0fu || tx_alloc_rx_rep_slot_for_qp(comm, &req, 2u, 4u, t0, &extra)) {
        fprintf(stderr, "FAIL[12b]: seen=0x%x extra=%u inflight=%u\n", seen_mask, extra, comm->rx_rep_inflight);
        ok = false;
    }
    /* other QPs remain allocatable independently */
    uint8_t q1_slot = 0xffu;
    if (!tx_alloc_rx_rep_slot_for_qp(comm, &req, 1u, 4u, t0, &q1_slot) || (q1_slot % 4u) != 1u) {
        fprintf(stderr, "FAIL[12c]: q1_slot=%u\n", q1_slot);
        ok = false;
    }
    free(comm);
    return ok;
}

static void report_port2(vxfec_send_comm_t *comm, uint32_t seq, uint16_t received)
{
    vxfec_tx_slot_t req = {.comm = comm, .msg_seq = seq, .tx_qp_pkts = {4u, 4u, 4u, 4u}};
    uint16_t counts[] = {4u, 4u, received, 4u};
    apply_port_feedback(&req, 0u, counts, sizeof(counts), received < 4u, 1u);
}

/* A receipt can split a streak even when one or two later misses finished first. */
static bool check_reordered_receipts(void)
{
    static const struct {
        uint32_t order[4], success;
        uint8_t expected;
    } cases[] = {
        {{13u, 12u, 11u, 10u}, 12u, 1u},
        {{11u, 13u, 12u, 14u}, 12u, 2u},
        {{UINT32_MAX - 1u, 1u, UINT32_MAX, 2u}, UINT32_MAX, 2u},
    };
    vxfec_send_comm_t *comm = calloc(1, sizeof(*comm));
    if (!comm)
        return false;
    bool ok = true;
    for (size_t i = 0u; i < sizeof(cases) / sizeof(cases[0]); i++) {
        memset(comm, 0, sizeof(*comm));
        comm->num_ports = 4u;
        comm->features = VXFEC_HELLO_PATH_PROBE;
        swrr_ring_init(&comm->swrr_ring, 4u, 77u);
        for (unsigned j = 0; j < 4; j++) {
            uint32_t seq = cases[i].order[j];
            report_port2(comm, seq, seq == cases[i].success ? 4u : 0u);
            ok &= !comm->blackhole_mask && comm->swrr_ring.w[2] == 1u;
        }
        ok &= comm->port_health[2].dead_streak == cases[i].expected;
    }
    /* A partial loss clears a dead streak but still reduces the weight of a live port. */
    report_port2(comm, 3u, 4u);
    report_port2(comm, 4u, 4u);
    uint16_t recovered = comm->swrr_ring.w[2];
    report_port2(comm, 1u, 0u);
    ok &= recovered > 1u && comm->swrr_ring.w[2] == recovered;
    report_port2(comm, 5u, 2u);
    ok &= !comm->port_health[2].dead_streak && comm->swrr_ring.w[2] == 1u;
    if (!ok)
        fputs("FAIL: reordered receipts, stale losses or partial loss attribution\n", stderr);
    free(comm);
    return ok;
}

/* 13) Late DONE corrects loss history. Only a probe ACK can end an eviction. */
static bool check_late_done_replay(void)
{
    bool ok = true;
    int ctrl_tx_fd = socket(AF_INET, SOCK_DGRAM, 0);
    int ctrl_rx_fd = socket(AF_INET, SOCK_DGRAM, 0);
    struct sockaddr_in ctrl_rx_addr;
    memset(&ctrl_rx_addr, 0, sizeof(ctrl_rx_addr));
    ctrl_rx_addr.sin_family = AF_INET;
    ctrl_rx_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t alen = sizeof(ctrl_rx_addr);
    if (ctrl_tx_fd < 0 || ctrl_rx_fd < 0 || bind(ctrl_rx_fd, (struct sockaddr *)&ctrl_rx_addr, sizeof(ctrl_rx_addr)) != 0 ||
        getsockname(ctrl_rx_fd, (struct sockaddr *)&ctrl_rx_addr, &alen) != 0) {
        if (ctrl_tx_fd >= 0)
            close(ctrl_tx_fd);
        if (ctrl_rx_fd >= 0)
            close(ctrl_rx_fd);
        return false;
    }

    vxfec_send_comm_t *comm = calloc(1, sizeof(*comm));
    if (!comm) {
        close(ctrl_tx_fd);
        close(ctrl_rx_fd);
        return false;
    }
    comm->cookie = 0x51a2u;
    comm->connected = true;
    comm->num_ports = 4u;
    comm->features = VXFEC_HELLO_PATH_PROBE;
    comm->cfg_epoch = vxf_sim_epoch();
    comm->ctrl_fd = ctrl_rx_fd;
    comm->next_msg_seq = 13u;
    harq_pacer_init(&comm->pacer, 1024 * 1024, 32 * 1024, 4 * 1024 * 1024, 25000000ULL, 500000000ULL, 1000000ULL, 1000ULL);
    swrr_ring_init(&comm->swrr_ring, 4u, 77u);
    for (uint32_t i = 0u; i < VXFEC_TX_HASH_SLOTS; i++)
        comm->tx_seq_hash[i] = -1;

    /* evict port 2 at msg_seq=12 */
    comm->port_health[2].dead_streak = 3u;
    comm->port_health[2].dead_seq = 12u;
    comm->blackhole_mask = (1u << 2u);
    comm->has_nonuniform_weights =
        swrr_ring_update_delay(&comm->swrr_ring, 0u, 0u, 0u, &comm->loss_evicted_mask, 0u, comm->blackhole_mask, false);
    comm->blackhole_mask = comm->swrr_ring.blackhole_mask;

    /* retired pre-eviction gen 10, eviction gen 12, post-eviction gen 14 (already had port 2), post-eviction gen 15 */
    const uint32_t retired[] = {10u, 12u, 14u, 15u};
    for (uint32_t i = 0u; i < 4u; i++) {
        comm->retired_done_seq[retired[i]] = retired[i];
        comm->retired_pending_delay_mask[retired[i]] = 0xfu;
    }
    comm->retired_pending_delay_mask[14u] &= ~(1u << 2u);

    vxfec_ctrl_pkt_t cp;
    memset(&cp, 0, sizeof(cp));
    cp.magic = VXFEC_NET_MAGIC;
    cp.cookie = comm->cookie;
    cp.pkt_type = PKT_DONE;
    cp.flags = CTRL_FLAG_DELAY_MASK;

    /* active pre-eviction generation seq=10 with rx_cnts[2]=4 must NOT revive port 2 (!has_loss and has_loss) */
    vxfec_tx_slot_t active_pre;
    memset(&active_pre, 0, sizeof(active_pre));
    active_pre.comm = comm;
    active_pre.msg_seq = 10u;
    uint16_t rx_pre[4] = {4u, 4u, 4u, 4u};
    for (uint32_t q = 0u; q < 4u; q++)
        active_pre.tx_qp_pkts[q] = 4u;
    apply_port_feedback(&active_pre, 0u, rx_pre, sizeof(rx_pre), false, 1u);
    if (comm->blackhole_mask != (1u << 2u) || comm->swrr_ring.w[2] != 0u || comm->port_health[2].dead_streak != 3u) {
        fprintf(stderr, "FAIL[13a0]: active pre-eviction (!has_loss) revived bh=0x%x w2=%u streak=%u\n", comm->blackhole_mask,
                comm->swrr_ring.w[2], comm->port_health[2].dead_streak);
        ok = false;
    }
    uint16_t rx_pre_loss[4] = {2u, 4u, 4u, 4u};
    apply_port_feedback(&active_pre, 0u, rx_pre_loss, sizeof(rx_pre_loss), true, 1u);
    if (comm->blackhole_mask != (1u << 2u) || comm->swrr_ring.w[2] != 0u || comm->port_health[2].dead_streak != 3u) {
        fprintf(stderr, "FAIL[13a1]: active pre-eviction (has_loss) revived bh=0x%x w2=%u streak=%u\n", comm->blackhole_mask,
                comm->swrr_ring.w[2], comm->port_health[2].dead_streak);
        ok = false;
    }

    /* pre-eviction seq 10 and eviction seq 12 must NOT revive port 2 */
    cp.msg_seq = 10u;
    cp.ir_count = (1u << 2u);
    (void)sendto(ctrl_tx_fd, &cp, sizeof(cp), 0, (struct sockaddr *)&ctrl_rx_addr, sizeof(ctrl_rx_addr));
    cp.msg_seq = 12u;
    (void)sendto(ctrl_tx_fd, &cp, sizeof(cp), 0, (struct sockaddr *)&ctrl_rx_addr, sizeof(ctrl_rx_addr));
    /* post-eviction seq 14 with already-reported bit 2 and newly delayed bit 3 must NOT revive port 2 */
    cp.msg_seq = 14u;
    cp.ir_count = (1u << 2u) | (1u << 3u);
    (void)sendto(ctrl_tx_fd, &cp, sizeof(cp), 0, (struct sockaddr *)&ctrl_rx_addr, sizeof(ctrl_rx_addr));
    (void)vxf_progress_send_comm(comm);
    if (comm->blackhole_mask != (1u << 2u) || comm->port_health[2].dead_streak != 3u) {
        fprintf(stderr, "FAIL[13a]: stale replay revived bh=0x%x streak=%u\n", comm->blackhole_mask,
                comm->port_health[2].dead_streak);
        ok = false;
    }

    /* Even fresh delayed data cannot revive a dead port. */
    cp.msg_seq = 15u;
    cp.ir_count = (1u << 2u);
    (void)sendto(ctrl_tx_fd, &cp, sizeof(cp), 0, (struct sockaddr *)&ctrl_rx_addr, sizeof(ctrl_rx_addr));
    (void)vxf_progress_send_comm(comm);
    if (comm->blackhole_mask != (1u << 2u) || comm->port_health[2].dead_streak != 3u) {
        fprintf(stderr, "FAIL[13b]: fresh post-eviction replay revived bh=0x%x streak=%u\n", comm->blackhole_mask,
                comm->port_health[2].dead_streak);
        ok = false;
    }

    /* Active feedback from a later generation cannot revive port 2 either. */
    vxfec_tx_slot_t active_post;
    memset(&active_post, 0, sizeof(active_post));
    active_post.comm = comm;
    active_post.msg_seq = 17u;
    for (uint32_t q = 0u; q < 4u; q++)
        active_post.tx_qp_pkts[q] = 4u;
    apply_port_feedback(&active_post, 0u, rx_pre, sizeof(rx_pre), false, 1u);
    if (comm->blackhole_mask != (1u << 2u) || comm->port_health[2].dead_streak != 3u) {
        fprintf(stderr, "FAIL[13b1]: active post-eviction gen revived bh=0x%x streak=%u\n", comm->blackhole_mask,
                comm->port_health[2].dead_streak);
        ok = false;
    }

    /* Only the matching probe ACK recovers; fence all previously issued data. */
    comm->port_health[2].epoch = 99u;
    comm->next_msg_seq = 18u;
    cp.pkt_type = PKT_PATH_PROBE_ACK;
    cp.msg_seq = 99u;
    cp.ecn_port_mask = 1u << 2u;
    cp.esi = 2u;
    (void)sendto(ctrl_tx_fd, &cp, sizeof(cp), 0, (struct sockaddr *)&ctrl_rx_addr, sizeof(ctrl_rx_addr));
    (void)vxf_progress_send_comm(comm);
    cp.pkt_type = PKT_DONE;

    /* pre-recovery loss reports (seq=15,16,17 through revive_seq=17) must NOT rebuild dead_streak or re-evict port 2 */
    for (uint32_t s_old = 15u; s_old <= 17u; s_old++)
        report_port2(comm, s_old, 0u);
    if (comm->blackhole_mask != 0u || comm->port_health[2].dead_streak != 0u) {
        fprintf(stderr, "FAIL[13b2]: pre-recovery loss rebuilt dead_streak bh=0x%x streak=%u\n", comm->blackhole_mask,
                comm->port_health[2].dead_streak);
        ok = false;
    }
    /* post-recovery loss reports (seq=18,19,20 > revive_seq=17) DO rebuild dead_streak and re-evict port 2 */
    comm->next_msg_seq = 21u;
    report_port2(comm, 20u, 0u);
    report_port2(comm, 18u, 0u);
    report_port2(comm, 19u, 0u);
    if (comm->blackhole_mask != (1u << 2u) || comm->port_health[2].dead_streak != 3u) {
        fprintf(stderr, "FAIL[13b3]: post-recovery loss did not re-evict bh=0x%x streak=%u\n", comm->blackhole_mask,
                comm->port_health[2].dead_streak);
        ok = false;
    }
    comm->blackhole_mask = 0u;
    comm->port_health[2] = (vxfec_port_health_t){0};
    swrr_ring_init(&comm->swrr_ring, 4u, 77u);

    /* EWMA aging across 3 completed generations (20, 21, 22) followed by late recovery on gen 20 */
    comm->loss_ewma = 0.05;
    comm->ewma_hist_base = 0.0;
    comm->ewma_hist_head = 0u;
    comm->ewma_hist_cnt = 0u;
    const uint32_t seqs[3] = {20u, 21u, 22u};
    const uint32_t losts[3] = {10u, 20u, 20u};
    for (uint32_t i = 0u; i < 3u; i++) {
        vxfec_tx_slot_t *s = &comm->tx_pool[i];
        memset(s, 0, sizeof(*s));
        s->slot_idx = (uint8_t)i;
        s->in_use = true;
        s->wire_active = true;
        s->comm = comm;
        s->msg_seq = seqs[i];
        s->K = 100u;
        s->sym_T = 1024u;
        s->total_bytes = 100u * 1024u;
        comm->active_tx_mask |= (1ULL << i);
        tx_hash_insert(comm, i, seqs[i]);

        vxfec_ctrl_pkt_t done_p;
        memset(&done_p, 0, sizeof(done_p));
        done_p.magic = VXFEC_NET_MAGIC;
        done_p.cookie = comm->cookie;
        done_p.pkt_type = PKT_DONE;
        done_p.msg_seq = seqs[i];
        done_p.K = 100u;
        done_p.rx_pkts = 100u;
        done_p.esi = losts[i];
        (void)sendto(ctrl_tx_fd, &done_p, sizeof(done_p), 0, (struct sockaddr *)&ctrl_rx_addr, sizeof(ctrl_rx_addr));
        (void)vxf_progress_send_comm(comm);
    }
    /* pre-replay: 0.05 -> 0.06 -> 0.088 -> 0.1104; recovering gen 20 -> 0.05 -> 0.04 -> 0.072 -> 0.0976 */
    vxfec_ctrl_pkt_t late_p;
    memset(&late_p, 0, sizeof(late_p));
    late_p.magic = VXFEC_NET_MAGIC;
    late_p.cookie = comm->cookie;
    late_p.pkt_type = PKT_DONE;
    late_p.msg_seq = 20u;
    late_p.K = 100u;
    late_p.rx_pkts = 100u;
    late_p.esi = 0u;
    (void)sendto(ctrl_tx_fd, &late_p, sizeof(late_p), 0, (struct sockaddr *)&ctrl_rx_addr, sizeof(ctrl_rx_addr));
    (void)vxf_progress_send_comm(comm);
    if (comm->loss_ewma < 0.0975 || comm->loss_ewma > 0.0977) {
        fprintf(stderr, "FAIL[13c]: aged EWMA correction expected 0.0976 got %.6f\n", comm->loss_ewma);
        ok = false;
    }

    /* bootstrap reconciliation: first nonzero gen 30 (10/100) followed by gen 31 (20/100), then gen 30 recovers to 0 */
    comm->loss_ewma = 0.0;
    comm->ewma_hist_base = 0.0;
    comm->ewma_hist_head = 0u;
    comm->ewma_hist_cnt = 0u;
    const uint32_t bseqs[2] = {30u, 31u};
    const uint32_t blosts[2] = {10u, 20u};
    for (uint32_t i = 0u; i < 2u; i++) {
        vxfec_tx_slot_t *s = &comm->tx_pool[i];
        memset(s, 0, sizeof(*s));
        s->slot_idx = (uint8_t)i;
        s->in_use = true;
        s->wire_active = true;
        s->comm = comm;
        s->msg_seq = bseqs[i];
        s->K = 100u;
        s->sym_T = 1024u;
        s->total_bytes = 100u * 1024u;
        comm->active_tx_mask |= (1ULL << i);
        tx_hash_insert(comm, i, bseqs[i]);

        vxfec_ctrl_pkt_t done_p;
        memset(&done_p, 0, sizeof(done_p));
        done_p.magic = VXFEC_NET_MAGIC;
        done_p.cookie = comm->cookie;
        done_p.pkt_type = PKT_DONE;
        done_p.msg_seq = bseqs[i];
        done_p.K = 100u;
        done_p.rx_pkts = 100u;
        done_p.esi = blosts[i];
        (void)sendto(ctrl_tx_fd, &done_p, sizeof(done_p), 0, (struct sockaddr *)&ctrl_rx_addr, sizeof(ctrl_rx_addr));
        (void)vxf_progress_send_comm(comm);
    }
    late_p.msg_seq = 30u;
    late_p.esi = 0u;
    (void)sendto(ctrl_tx_fd, &late_p, sizeof(late_p), 0, (struct sockaddr *)&ctrl_rx_addr, sizeof(ctrl_rx_addr));
    (void)vxf_progress_send_comm(comm);
    /* expected: gen 31 becomes bootstrap sample => loss_ewma = 0.20 (NOT 0.04) */
    if (comm->loss_ewma < 0.1999 || comm->loss_ewma > 0.2001) {
        fprintf(stderr, "FAIL[13d]: bootstrap EWMA reconciliation expected 0.2000 got %.6f\n", comm->loss_ewma);
        ok = false;
    }

    /* EWMA correction looks up ewma_hist directly even when seq+64 collides in retired_done_seq[r_idx] */
    comm->loss_ewma = 0.0;
    comm->ewma_hist_base = 0.0;
    comm->ewma_hist_head = 0u;
    comm->ewma_hist_cnt = 0u;
    const uint32_t cseqs[2] = {30u, 30u + VXFEC_TX_WIRE_SLOTS};
    const uint32_t closts[2] = {10u, 20u};
    for (uint32_t i = 0u; i < 2u; i++) {
        vxfec_tx_slot_t *s = &comm->tx_pool[i];
        memset(s, 0, sizeof(*s));
        s->slot_idx = (uint8_t)i;
        s->in_use = true;
        s->wire_active = true;
        s->comm = comm;
        s->msg_seq = cseqs[i];
        s->K = 100u;
        s->sym_T = 1024u;
        s->total_bytes = 100u * 1024u;
        comm->active_tx_mask |= (1ULL << i);
        tx_hash_insert(comm, i, cseqs[i]);

        vxfec_ctrl_pkt_t done_p;
        memset(&done_p, 0, sizeof(done_p));
        done_p.magic = VXFEC_NET_MAGIC;
        done_p.cookie = comm->cookie;
        done_p.pkt_type = PKT_DONE;
        done_p.msg_seq = cseqs[i];
        done_p.K = 100u;
        done_p.rx_pkts = 100u;
        done_p.esi = closts[i];
        (void)sendto(ctrl_tx_fd, &done_p, sizeof(done_p), 0, (struct sockaddr *)&ctrl_rx_addr, sizeof(ctrl_rx_addr));
        (void)vxf_progress_send_comm(comm);
    }
    /* retired_done_seq[30] is now 30+64, NOT 30; late replay for seq=30 must still reconcile via ewma_hist */
    late_p.msg_seq = 30u;
    late_p.esi = 0u;
    (void)sendto(ctrl_tx_fd, &late_p, sizeof(late_p), 0, (struct sockaddr *)&ctrl_rx_addr, sizeof(ctrl_rx_addr));
    (void)vxf_progress_send_comm(comm);
    if (comm->loss_ewma < 0.1999 || comm->loss_ewma > 0.2001) {
        fprintf(stderr, "FAIL[13e]: collided retired_done_seq blocked ewma_hist reconciliation got %.6f\n", comm->loss_ewma);
        ok = false;
    }

    close(ctrl_tx_fd);
    close(ctrl_rx_fd);
    free(comm);
    return ok;
}

static vxfec_recent_done_t *record_missing_original(vxfec_recv_comm_t *comm, uint32_t seq, uint32_t k, uint32_t esi, uint8_t rslot,
                                                    uint8_t token, uint16_t gen)
{
    uint8_t received[2048u / 8u];
    memset(received, 0xff, sizeof(received));
    received[esi >> 3u] &= (uint8_t)~(1u << (esi & 7u));
    vxfec_rx_req_t req = {.rslot_idx = rslot, .cts_token = token, .rdma_cts_sent = token != 0u};
    vxfec_rx_slot_t slot = {
        .msg_seq = seq, .K = k, .gen_idx = gen, .sys_bitmap = received, .bound_req = &req, .last_pkt_ns = 1000000ULL};
    rx_record_done(comm, seq, (vxfec_done_stats_t){.K = k, .lost = 1u, .rx_pkts = k}, false);
    rx_cache_missing_sys(comm, &slot, true);
    return &comm->recent_done[seq & (VXFEC_RECENT_DONE_CACHE - 1u)];
}

/* A passive dequeue time alone cannot establish network delay. */
static bool check_passive_done_timing(void)
{
    int fds[2];
    vxfec_recv_comm_t *comm = calloc(1, sizeof(*comm));
    if (!comm || socketpair(AF_UNIX, SOCK_DGRAM, 0, fds) != 0) {
        free(comm);
        return false;
    }
    comm->num_ports = 4u;
    comm->ctrl_fd = -1;
    memset(comm->fds, -1, sizeof(comm->fds));
    comm->fds[2] = fds[1];
    bool ok = true;
    const uint64_t polls[] = {0u, 1001000u, 5000000u};
    for (uint32_t i = 0; i < 3u; i++) {
        uint32_t seq = i + 1u;
        /* The reference time in record_missing_original is 1 ms. */
        record_missing_original(comm, seq, 128u, 5u, 0u, 0u, 0u);
        comm->last_rx_poll_ns = polls[i];
        struct {
            vxfec_wire_hdr_t header;
            uint32_t data;
        } packet = {.header = {.magic = VXFEC_NET_MAGIC,
                               .pkt_type = PKT_DATA,
                               .flags = WIRE_FLAG_RS_CAUCHY8,
                               .msg_seq = seq,
                               .tag_seq = seq,
                               .sym_T = 4u,
                               .sym_len = 4u,
                               .total_bytes = 512u,
                               .K = 128u,
                               .esi = 5u}};
        ok &= send(fds[0], &packet, sizeof(packet), 0) == (ssize_t)sizeof(packet);
        vxf_rx_bg_peek_data_ports(comm);
        const vxfec_done_stats_t *stats = rx_lookup_done(comm, seq, NULL);
        ok &= stats && !stats->lost && stats->delay_mask == (i == 2u ? 4u : 0u);
    }
    if (!ok)
        fputs("FAIL: passive arrival did not distinguish worker stall from measured path delay\n", stderr);
    close(fds[0]);
    close(fds[1]);
    free(comm);
    return ok;
}

static vxfec_tx_slot_t *setup_cached_done(vxfec_send_comm_t *tx, uint32_t seq, uint32_t k)
{
    tx->connected = true;
    tx->num_ports = 4u;
    tx->features = VXFEC_HELLO_PATH_PROBE;
    tx->next_msg_seq = seq + 1u;
    vxf_init_send_comm_pacer(tx, mono_ns());
    vxfec_tx_slot_t *req = &tx->tx_pool[0];
    *req = (vxfec_tx_slot_t){.comm = tx,
                             .msg_seq = seq,
                             .in_use = true,
                             .wire_active = true,
                             .initial_tail_sent = true,
                             .K = k,
                             .tx_sys_cursor = k,
                             .sym_T = 1280u,
                             .total_bytes = k * 1280u};
    tx->inflight_bytes = req->queued_bytes = req->total_bytes;
    tx->active_tx_mask = 1u;
    memset(tx->tx_seq_hash, -1, sizeof(tx->tx_seq_hash));
    tx_hash_insert(tx, 0u, req->msg_seq);
    return req;
}

static bool deliver_done(vxfec_send_comm_t *tx, const void *packet, size_t len)
{
    int fds[2];
    if (socketpair(AF_UNIX, SOCK_DGRAM, 0, fds) != 0)
        return false;
    tx->ctrl_fd = fds[1];
    bool ok = send(fds[0], packet, len, 0) == (ssize_t)len;
    if (ok)
        (void)vxf_progress_send_comm(tx);
    close(fds[0]);
    close(fds[1]);
    tx->ctrl_fd = -1;
    return ok && tx->tx_pool[0].done && !tx->inflight_bytes;
}

static bool check_cached_done_receipts(void)
{
    vxfec_send_comm_t *tx = calloc(1, sizeof(*tx));
    if (!tx)
        return false;
    bool ok = true;
    /* Port 2 carried only a missing repair. A duplicate can bring the total
     * back to 64 without proving that any packet on port 2 arrived. */
    for (uint32_t received = 63u; received <= 64u; received++) {
        memset(tx, 0, sizeof(*tx));
        vxfec_tx_slot_t *req = setup_cached_done(tx, 3u, 63u);
        report_port2(tx, 1u, 0u);
        report_port2(tx, 2u, 0u);
        req->tx_proactive_cursor = req->proactive_target = 1u;
        req->tx_qp_pkts[0] = req->tx_qp_pkts[1] = req->tx_qp_pkts[3] = 21u;
        req->tx_qp_pkts[2] = 1u;
        vxfec_ctrl_pkt_t done = {.magic = VXFEC_NET_MAGIC, .pkt_type = PKT_DONE, .msg_seq = 3u, .K = 63u, .rx_pkts = received};
        ok &= deliver_done(tx, &done, sizeof(done));
        ok &= tx->port_health[2].dead_streak == 2u && tx->swrr_ring.w[2] == 1u;
        report_port2(tx, 4u, 0u);
        ok &= tx->blackhole_mask == (1u << 2);
    }
    if (!ok)
        fputs("FAIL: cached DONE credited a port carrying only a missing repair\n", stderr);

    /* The receipt at seq 2 splits the streak even if seq 1 finishes later,
     * or an earlier ACK has already credited all the bytes. */
    bool clean = true;
    for (unsigned reordered = 0; reordered < 2; reordered++) {
        for (unsigned credited = 0; credited < 2; credited++) {
            memset(tx, 0, sizeof(*tx));
            vxfec_tx_slot_t *req = setup_cached_done(tx, 2u, 16u);
            for (unsigned p = 0; p < 4; p++)
                req->tx_qp_pkts[p] = 4u;
            if (credited) {
                req->win_rx_pkts = 16u;
                req->win_acked_bytes = req->total_bytes;
                tx->inflight_bytes = req->queued_bytes = 0u;
            }
            if (!reordered)
                report_port2(tx, 1u, 0u);
            vxfec_ctrl_pkt_t done = {.magic = VXFEC_NET_MAGIC, .pkt_type = PKT_DONE, .msg_seq = 2u, .K = 16u, .rx_pkts = 16u};
            clean &= deliver_done(tx, &done, sizeof(done));
            if (reordered)
                report_port2(tx, 1u, 0u);
            report_port2(tx, 3u, 0u);
            report_port2(tx, 4u, 0u);
            clean &= !tx->blackhole_mask && tx->port_health[2].revive_seq == 2u && tx->port_health[2].dead_streak == 2u;
        }
    }
    if (!clean)
        fputs("FAIL: cached systematic DONE failed to split a reordered loss streak\n", stderr);
    free(tx);
    return ok && clean;
}

/* Port 2 carried one original. Either the original DONE counted it or a
 * subsequent correction identified it as delayed. Both orders must split
 * the miss streak, even though a cached DONE omits the per-port counters. */
static bool check_done_order(bool delayed, bool cached_first)
{
    vxfec_send_comm_t *tx = calloc(1, sizeof(*tx));
    if (!tx)
        return false;
    vxfec_tx_slot_t *req = setup_cached_done(tx, 2u, 63u);
    report_port2(tx, 1u, 0u);
    req->tx_proactive_cursor = req->proactive_target = 1u;
    req->tx_qp_pkts[0] = req->tx_qp_pkts[1] = req->tx_qp_pkts[3] = 21u;
    req->tx_qp_pkts[2] = 1u;
    struct {
        vxfec_ctrl_pkt_t hdr;
        uint16_t counts[4];
    } original = {.hdr = {.magic = VXFEC_NET_MAGIC, .pkt_type = PKT_DONE, .msg_seq = 2u, .K = 63u, .rx_pkts = 63u},
                  .counts = {20u, 21u, 1u, 21u}};
    vxfec_ctrl_pkt_t cached = original.hdr;
    if (delayed) {
        original.hdr.esi = 1u;
        original.counts[0] = 21u;
        original.counts[2] = 0u;
        cached.flags = CTRL_FLAG_DELAY_MASK;
        cached.ir_count = 1u << 2;
    }

    bool ok = true;
    if (cached_first) {
        ok &= deliver_done(tx, &cached, sizeof(cached));
        /* Three counters include port 2, but the fourth is required to trust the payload. */
        ok &= deliver_done(tx, &original, sizeof(original) - sizeof(uint16_t));
        ok &= tx->port_health[2].dead_streak == (delayed ? 0u : 1u) && tx->swrr_ring.w[2] == 1u;
    }
    ok &= deliver_done(tx, &original, sizeof(original));
    if (!cached_first)
        ok &= deliver_done(tx, &cached, sizeof(cached));
    ok &= tx->port_health[2].revive_seq == 2u && !tx->port_health[2].dead_streak;
    if (cached_first || delayed)
        ok &= tx->swrr_ring.w[2] == 1u;
    report_port2(tx, 3u, 0u);
    /* A duplicate cannot erase the newer miss or award more weight. */
    uint32_t weight = tx->swrr_ring.q_w[2];
    ok &= deliver_done(tx, &original, sizeof(original));
    ok &= tx->port_health[2].dead_streak == 1u && tx->swrr_ring.q_w[2] == weight;
    report_port2(tx, 4u, 0u);
    ok &= !tx->blackhole_mask && tx->port_health[2].dead_streak == 2u;
    if (!ok)
        fprintf(stderr, "FAIL: DONE order delayed=%d cached_first=%d streak=%u bh=0x%x\n", delayed, cached_first,
                tx->port_health[2].dead_streak, tx->blackhole_mask);
    free(tx);
    return ok;
}

/* An exact cached DONE after a tail timeout confirms delivery without
 * measuring the timeout as network latency. Exercise the actual retry. */
static bool check_tail_retry_done(bool marked_ir)
{
    int fds[2];
    vxfec_send_comm_t *tx = calloc(1, sizeof(*tx));
    vxfec_recv_comm_t *rx = calloc(1, sizeof(*rx));
    if (!tx || !rx || socketpair(AF_UNIX, SOCK_DGRAM, 0, fds) != 0) {
        free(tx);
        free(rx);
        return false;
    }
    vxfec_tx_slot_t *req = setup_cached_done(tx, 2u, 128u);
    tx->ctrl_fd = fds[1];
    tx->data_connected = true;
    for (unsigned p = 0; p < tx->num_ports; p++) {
        tx->fds[p] = fds[1];
        req->tx_qp_pkts[p] = 32u;
    }
    tx->pacer.min_rtt_ns = tx->pacer.srtt_ns = 100000u;
    tx->pacer.min_rtt_stamp_ns = mono_ns();
    uint64_t rate = tx->pacer.rate_Bps;
    req->burst_end_tx_ns = req->last_tail_ns = mono_ns() - 10000000u;
    rx->ctrl_fd = fds[0];
    rx->ctrl_connected = true;
    rx->num_ports = tx->num_ports;
    rx_record_done(rx, req->msg_seq,
                   (vxfec_done_stats_t){.K = req->K, .rx_pkts = req->K, .ecn_ce = marked_ir, .ecn_mask = marked_ir}, false);
    (void)vxf_progress_send_comm(tx);
    vxfec_wire_hdr_t tail;
    bool ok = recv(fds[0], &tail, sizeof(tail), MSG_DONTWAIT) == (ssize_t)sizeof(tail) && tail.pkt_type == PKT_TAIL;
    if (ok && marked_ir) {
        /* A repair request in flight can still report a real congestion mark. */
        vxfec_ctrl_pkt_t ir = {.magic = VXFEC_NET_MAGIC,
                               .msg_seq = req->msg_seq,
                               .pkt_type = PKT_HARQ_IR,
                               .K = req->K,
                               .esi = req->K,
                               .rx_pkts = req->K - 3u,
                               .ir_count = 5u,
                               .flags = WIRE_FLAG_RQ_GF2,
                               .ecn_ce_pkts = 1u,
                               .ecn_port_mask = 1u};
        ok = send(fds[0], &ir, sizeof(ir), 0) == (ssize_t)sizeof(ir);
    }
    if (ok) {
        rx_process_wire_pkt(rx, 0u, (uint8_t *)&tail, sizeof(tail), false, mono_ns());
        (void)vxf_progress_send_comm(tx);
    }
    ok &= req->done && !tx->inflight_bytes && tx->pacer.srtt_ns == 100000u;
    if (marked_ir)
        ok &= tx->pacer.ecn_alpha > 0.0 && tx->pacer.rate_Bps < rate;
    else
        ok &= tx->port_health[2].revive_seq == 2u && tx->pacer.rate_Bps == rate;
    if (!ok)
        fprintf(stderr, "FAIL: exact DONE after tail timeout marked_ir=%d done=%d srtt=%llu rate=%llu\n", marked_ir, req->done,
                (unsigned long long)tx->pacer.srtt_ns, (unsigned long long)tx->pacer.rate_Bps);
    close(fds[0]);
    close(fds[1]);
    free(rx);
    free(tx);
    return ok;
}

/* A status-only replay after a tail retry releases credit without healing
 * a pinned port or measuring RTT from the original burst. */
static bool check_active_status_only_done(vxfec_send_comm_t *tx, uint32_t k, const vxfec_ctrl_pkt_t *done)
{
    vxfec_tx_slot_t *req = setup_cached_done(tx, done->msg_seq, k);
    report_port2(tx, done->msg_seq - 2u, 0u);
    report_port2(tx, done->msg_seq - 1u, 0u);
    uint32_t weight = tx->swrr_ring.q_w[2];
    tx->pacer.srtt_ns = 100000u;
    req->burst_end_tx_ns = mono_ns() - 10000000u;
    req->last_tail_ns = mono_ns() - 50000u;
    req->tx_qp_pkts[2] = 1u;
    req->tx_qp_pkts[0] = (uint16_t)(k - 1u);
    bool ok = deliver_done(tx, done, sizeof(*done));
    ok &= tx->pacer.srtt_ns == 100000u && !tx->ewma_hist_cnt && tx->port_health[2].dead_streak == 2u &&
          tx->swrr_ring.q_w[2] == weight;
    if (!ok)
        fprintf(stderr, "FAIL: active status-only DONE K=%u done=%d srtt=%llu streak=%u weight=%u->%u\n", k, req->done,
                (unsigned long long)tx->pacer.srtt_ns, tx->port_health[2].dead_streak, weight, tx->swrr_ring.q_w[2]);
    return ok;
}

/* Completing an old gap overwrites the latest generation's exact receive counts. */
static bool check_status_only_done(uint32_t k)
{
    vxfec_recv_comm_t *rx = calloc(1, sizeof(*rx));
    vxfec_send_comm_t *tx = calloc(1, sizeof(*tx));
    if (!rx || !tx) {
        free(rx);
        free(tx);
        return false;
    }
    const uint32_t seq = VXFEC_DONE_RING + 1u;
    for (uint32_t i = 2u; i <= seq; i++)
        rx_record_done(rx, i, (vxfec_done_stats_t){.K = k, .lost = i == seq}, false);
    bool ok = rx_prepare_done(rx, 1u);
    rx_record_done(rx, 1u, (vxfec_done_stats_t){.K = k}, false);
    const vxfec_done_stats_t *stats = rx_lookup_done(rx, seq, NULL);
    if (stats) {
        vxfec_ctrl_pkt_t replay = rx_done_header(rx, seq, 0u, stats, false);
        ok &= check_active_status_only_done(tx, k, &replay);
        /* If the original DONE arrived first, the replay cannot overwrite its loss sample. */
        tx_record_loss(tx, seq, k, 1u);
        double original = tx->loss_ewma;
        tx_handle_late_done(tx, &replay, NULL, 0u);
        ok &= tx->loss_ewma == original;
        /* A genuine correction with the exact generation size must still apply. */
        replay.K = k;
        replay.esi = 0u;
        tx_handle_late_done(tx, &replay, NULL, 0u);
        ok &= tx->loss_ewma == 0.0;
    } else {
        ok = false;
    }
    if (!ok)
        fprintf(stderr, "FAIL: status-only DONE and exact loss correction confused for K=%u\n", k);
    vxf_rx_done_range_discard(&rx->pending_done, UINT64_MAX);
    free(rx);
    free(tx);
    return ok;
}

/* 14) CTS token reuse invalidation and newest-seq selection in rx_try_post_done_rdma_imm */
static bool check_rdma_completion_keys(void)
{
    bool ok = true;
    vxfec_recv_comm_t *rcomm = calloc(1, sizeof(*rcomm));
    if (!rcomm)
        return false;
    rcomm->cookie = 0x77b1u;
    rcomm->num_ports = 4u;
    rcomm->ctrl_fd = -1;
    rcomm->peer_srtt_ns = 200000ULL;

    vxfec_recent_done_t *entry = record_missing_original(rcomm, 201u, 64u, 5u, 0u, 1u, 0u);

    /* invalidating unrelated token=2 preserves token=1 */
    rx_invalidate_rdma_done_token(rcomm, 0u, 2u);
    if (entry->rdma_key == 0u) {
        fprintf(stderr, "FAIL[14a]: unrelated token invalidation cleared token=1\n");
        ok = false;
    }
    /* reusing token=1 clears old entry so a stale immediate cannot change the loss for sequence 201 */
    rx_invalidate_rdma_done_token(rcomm, 0u, 1u);
    rcomm->prev_rx_poll_ns = 3000000ULL;
    rx_try_post_done_rdma_imm(rcomm, 1u, 0u, 1u, 0u, 5u, 3000000ULL);
    const vxfec_done_stats_t *stats = rx_lookup_done(rcomm, 201u, NULL);
    if (entry->rdma_key != 0u || !stats || stats->lost != 1u) {
        fprintf(stderr, "FAIL[14b]: reused token matched stale entry key=0x%x lost201=%u\n", entry->rdma_key,
                stats ? stats->lost : UINT32_MAX);
        ok = false;
    }

    /* duplicate key at lower index (older seq=210) and higher index (newer seq=220): must pick newest seq=220 */
    record_missing_original(rcomm, 210u, 64u, 7u, 0u, 4u, 0u);
    record_missing_original(rcomm, 220u, 64u, 7u, 0u, 4u, 0u);
    rx_try_post_done_rdma_imm(rcomm, 2u, 0u, 4u, 0u, 7u, 3000000ULL);
    const vxfec_done_stats_t *older = rx_lookup_done(rcomm, 210u, NULL);
    const vxfec_done_stats_t *newer = rx_lookup_done(rcomm, 220u, NULL);
    if (!older || !newer || older->lost != 1u || newer->lost != 0u) {
        fprintf(stderr, "FAIL[14c]: expected newest seq=220 updated (lost210=%u lost220=%u)\n", older ? older->lost : UINT32_MAX,
                newer ? newer->lost : UINT32_MAX);
        ok = false;
    }

    /* Preserve the full 14-bit sliced generation index in the RDMA key. */
    entry = record_missing_original(rcomm, 230u, 64u, 9u, 3u, 5u, 10000u);
    rx_try_post_done_rdma_imm(rcomm, 1u, 3u, 5u, 10000u, 9u, 3000000ULL);
    stats = rx_lookup_done(rcomm, 230u, NULL);
    rx_invalidate_rdma_done_token(rcomm, 3u, 5u);
    if (!stats || stats->lost != 0u || entry->rdma_key != 0u) {
        fprintf(stderr, "FAIL[14d]: high gen_idx=10000 failed (lost230=%u key=0x%x)\n", stats ? stats->lost : UINT32_MAX,
                entry->rdma_key);
        ok = false;
    }

    /* full generation coverage for K > 1024 (e.g. K=2048, late original esi=1500) */
    record_missing_original(rcomm, 240u, 2048u, 1500u, 0u, 0u, 0u);
    bool changed = rx_record_post_done_arrival(rcomm, 240u, 3u, 1500u, 3000000ULL);
    stats = rx_lookup_done(rcomm, 240u, NULL);
    if (!changed || !stats || stats->lost != 0u || stats->delay_mask != (1u << 3u)) {
        fprintf(stderr, "FAIL[14e]: K=2048 esi=1500 failed (changed=%d lost=%u mask=0x%x)\n", changed,
                stats ? stats->lost : UINT32_MAX, stats ? stats->delay_mask : 0u);
        ok = false;
    }
    for (uint32_t ci = 0u; ci < VXFEC_RECENT_DONE_CACHE; ci++)
        free(rcomm->recent_done[ci].missing_heap);
    free(rcomm);
    return ok;
}

static bool check_recent_done_cache(void)
{
    vxfec_recv_comm_t *comm = calloc(1, sizeof(*comm));
    if (!comm)
        return false;

    comm->num_ports = 1u;
    vxfec_recent_done_t *entry = record_missing_original(comm, 1u, 13u, 12u, 0u, 0u, 0u);
    bool ok = entry->msg_seq == 0u;

    /* Clean completions that alias the cache index preserve an older missing original. */
    comm->num_ports = 2u;
    uint32_t seq = 1u + VXFEC_RECENT_DONE_CACHE;
    entry = record_missing_original(comm, seq, 13u, 12u, 0u, 0u, 0u);
    rx_record_done(comm, seq + VXFEC_RECENT_DONE_CACHE, (vxfec_done_stats_t){.K = 13u, .rx_pkts = 13u}, false);
    ok &= !entry->missing_heap && entry->inline_missing[1] == 0x10u;
    ok &= rx_record_post_done_arrival(comm, seq, 1u, 12u, 1000001ULL);
    ok &= !rx_record_post_done_arrival(comm, seq, 1u, 12u, 1000002ULL);
    const vxfec_done_stats_t *stats = rx_lookup_done(comm, seq, NULL);
    ok &= stats && stats->lost == 0u && stats->delay_mask == 0u;

    /* Reusing the entry for a different loss must reject the displaced sequence. */
    seq += 2u * VXFEC_RECENT_DONE_CACHE;
    record_missing_original(comm, seq, 13u, 12u, 0u, 0u, 0u);
    uint32_t next = seq + VXFEC_RECENT_DONE_CACHE;
    entry = record_missing_original(comm, next, 13u, 12u, 0u, 0u, 0u);
    ok &= !rx_record_post_done_arrival(comm, seq, 1u, 12u, 3000000ULL);
    ok &= entry->msg_seq == next && !entry->missing_heap && entry->inline_missing[1] == 0x10u;
    rx_record_done(comm, next, (vxfec_done_stats_t){.K = 13u}, true);
    bool is_err = false;
    ok &= !entry->msg_seq && rx_lookup_done(comm, next, &is_err) && is_err;

    /* At the first size above the inline limit, the repair bitmap moves to the cache. */
    seq = next + VXFEC_RECENT_DONE_CACHE;
    vxfec_rx_req_t req = {0};
    vxfec_rx_slot_t slot = {.msg_seq = seq, .K = 129u, .bound_req = &req, .last_pkt_ns = 1000000ULL};
    slot.sys_bitmap = slot.inline_bitmap;
    memset(slot.sys_bitmap, 0xff, sizeof(slot.inline_bitmap));
    uint8_t *repaired = calloc(17u, 1u);
    if (!repaired) {
        free(comm);
        return false;
    }
    repaired[16] = 1u;
    slot.fec_repaired_bitmap = repaired;
    rx_record_done(comm, seq, (vxfec_done_stats_t){.K = slot.K, .lost = 1u}, false);
    rx_cache_missing_sys(comm, &slot, true);
    ok &= !slot.fec_repaired_bitmap && entry->missing_heap == repaired;
    vxf_reset_rx_slot(comm, &slot);
    ok &= rx_record_post_done_arrival(comm, seq, 1u, 128u, 1000001ULL);
    ok &= !rx_record_post_done_arrival(comm, seq, 1u, 128u, 1000002ULL);
    entry = record_missing_original(comm, seq + VXFEC_RECENT_DONE_CACHE, 128u, 127u, 0u, 0u, 0u);
    ok &= !entry->missing_heap && entry->inline_missing[15] == 0x80u;
    if (!ok)
        fputs("FAIL: recent completion tracking, cache replacement or duplicate handling\n", stderr);
    free(entry->missing_heap);
    free(comm);
    return ok;
}

/* 15) skew bucket min_step requires a full transmit-batch ESI gap (ceiling division) */
static bool check_skew_bucket_boundaries(void)
{
    bool ok = true;
    vxfec_recv_comm_t *rcomm = calloc(1, sizeof(*rcomm));
    if (!rcomm)
        return false;
    rcomm->num_ports = 4u;
    rcomm->peer_srtt_ns = 200000ULL;

    /* case A: K=640, max_batch=64 => span=40; esi 39 (b=0) vs esi 80 (b=2) has gap=41 < 64 => must NOT flag */
    vxfec_rx_slot_t slot;
    memset(&slot, 0, sizeof(slot));
    slot.K = 640u;
    rx_note_sys_batch(&slot, WIRE_FLAG_SUBBATCH64, false);
    rcomm->prev_rx_poll_ns = 1000000ULL;
    rx_record_port_arrival_skew(rcomm, &slot, 0u, 80u, 1000000ULL);
    rcomm->prev_rx_poll_ns = 2500000ULL;
    rx_record_port_arrival_skew(rcomm, &slot, 1u, 39u, 2500000ULL);
    if (slot.delay_port_mask != 0u) {
        fprintf(stderr, "FAIL[15a]: K=640 span=40 gap=41 falsely flagged mask=0x%x\n", slot.delay_port_mask);
        ok = false;
    }
    /* esi 120 (b=3) vs esi 39 (b=0) has gap=81 >= 64 => MUST flag port 1 */
    rcomm->prev_rx_poll_ns = 1000000ULL;
    rx_record_port_arrival_skew(rcomm, &slot, 0u, 120u, 1000000ULL);
    rcomm->prev_rx_poll_ns = 2500000ULL;
    rx_record_port_arrival_skew(rcomm, &slot, 1u, 39u, 2500000ULL);
    if (slot.delay_port_mask != (1u << 1u)) {
        fprintf(stderr, "FAIL[15b]: K=640 span=40 gap=81 did not flag port 1 mask=0x%x\n", slot.delay_port_mask);
        ok = false;
    }

    /* case B: K=1040, max_batch=64 => span=65; esi 64 (b=0) vs esi 65 (b=1) has gap=1 < 64 => must NOT flag */
    memset(&slot, 0, sizeof(slot));
    slot.K = 1040u;
    rx_note_sys_batch(&slot, WIRE_FLAG_SUBBATCH64, false);
    rcomm->prev_rx_poll_ns = 1000000ULL;
    rx_record_port_arrival_skew(rcomm, &slot, 0u, 65u, 1000000ULL);
    rcomm->prev_rx_poll_ns = 2500000ULL;
    rx_record_port_arrival_skew(rcomm, &slot, 2u, 64u, 2500000ULL);
    if (slot.delay_port_mask != 0u) {
        fprintf(stderr, "FAIL[15c]: K=1040 span=65 gap=1 falsely flagged mask=0x%x\n", slot.delay_port_mask);
        ok = false;
    }
    /* esi 130 (b=2) vs esi 64 (b=0) has gap=66 >= 64 => MUST flag port 2 */
    rcomm->prev_rx_poll_ns = 1000000ULL;
    rx_record_port_arrival_skew(rcomm, &slot, 0u, 130u, 1000000ULL);
    rcomm->prev_rx_poll_ns = 2500000ULL;
    rx_record_port_arrival_skew(rcomm, &slot, 2u, 64u, 2500000ULL);
    if (slot.delay_port_mask != (1u << 2u)) {
        fprintf(stderr, "FAIL[15d]: K=1040 span=65 gap=66 did not flag port 2 mask=0x%x\n", slot.delay_port_mask);
        ok = false;
    }
    free(rcomm);
    return ok;
}

#if VXFEC_ENABLE_SIM
/* 16) Backup traffic keeps its own delay and does not advance the primary blackout sequence. */
static bool check_asymmetric_link_sim(void)
{
    vxfec_nccl_set_asymmetric_link_sim(0x1u, 150000ULL, 2000000ULL, 0u, 2u, 1u);
    bool delay_ok = vxf_sim_port_delay_ns(0u) == 150000ULL && vxf_sim_port_delay_ns(1u) == 2000000ULL;
    bool blackout_ok = vxf_sim_should_drop_port_data(0u) && !vxf_sim_should_drop_port_data(1u) &&
                       !vxf_sim_should_drop_port_data(0u) && vxf_sim_should_drop_port_data(0u);
    vxfec_nccl_set_asymmetric_link_sim(0u, 0u, 0u, 0u, 0u, 0u);
    if (!delay_ok || !blackout_ok || vxf_sim_asym_enabled()) {
        fputs("FAIL[16]: asymmetric link delay or primary blackout sequence failed\n", stderr);
        return false;
    }
    return true;
}
#endif

/* 17) originals arriving during async FEC decode or after HARQ-IR request clear pending loss */
static bool check_async_loss_reconciliation(void)
{
    bool ok = true;
    vxfec_recv_comm_t *rcomm = calloc(1, sizeof(*rcomm));
    if (!rcomm)
        return false;
    rcomm->cookie = 0x99ccu;
    rcomm->num_ports = 4u;
    rcomm->ctrl_fd = -1;

    uint8_t bmp[4] = {0};
    uint8_t dst[16 * 64];
    memset(dst, 0, sizeof(dst));
    vxfec_rx_slot_t *slot = &rcomm->slots[0];
    slot->active = true;
    slot->msg_seq = 500u;
    slot->tag = 7u;
    slot->tag_seq = 1u;
    slot->K = 16u;
    slot->sym_T = 64u;
    slot->total_bytes = 16u * 64u;
    slot->msg_total_bytes = slot->total_bytes;
    slot->num_gens = 1u;
    slot->sys_bitmap = bmp;
    slot->sys_stage = dst;
    slot->rx_sys_cnt = 14u;
    for (uint32_t e = 0u; e < 16u; e++) {
        if (e != 3u && e != 7u)
            bmp[e >> 3u] |= (uint8_t)(1u << (e & 7u));
    }
    /* simulate async GPU decode started while ESIs 3 and 7 were missing (sys_bitmap bits 3 and 7 still 0) */
    slot->initial_missing_sys = 2u;
    slot->fec_repaired_bitmap = slot->inline_fec_bitmap;
    slot->inline_fec_bitmap[0] = (uint8_t)((1u << 3u) | (1u << 7u));
    memset(rcomm->msg_seq_hash, -1, sizeof(rcomm->msg_seq_hash));
    rcomm->active_slot_mask[0] = 1ULL;
    rx_hash_insert(rcomm, 0u, 500u);

    /* original ESI 3 arrives via direct RDMA while sys_bitmap[3]==0 */
    rx_apply_direct_sys_sym(rcomm, slot, 0u, 3u, false, 1000000ULL);
    if (slot->initial_missing_sys != 1u || (slot->inline_fec_bitmap[0] & (1u << 3u)) != 0u) {
        fprintf(stderr, "FAIL[17a]: direct sys during decode left missing=%u mask=0x%x\n", slot->initial_missing_sys,
                slot->inline_fec_bitmap[0]);
        ok = false;
    }
    /* duplicate ESI 3 must NOT decrement again */
    rx_apply_direct_sys_sym(rcomm, slot, 0u, 3u, false, 1100000ULL);
    if (slot->initial_missing_sys != 1u) {
        fprintf(stderr, "FAIL[17b]: duplicate direct sys decremented twice missing=%u\n", slot->initial_missing_sys);
        ok = false;
    }
    /* original ESI 7 arrives via wire packet while sys_bitmap[7]==0 */
    uint8_t wpkt[sizeof(vxfec_wire_hdr_t) + 64u];
    memset(wpkt, 0x5a, sizeof(wpkt));
    vxfec_wire_hdr_t wh = {
        .magic = VXFEC_NET_MAGIC,
        .cookie = rcomm->cookie,
        .pkt_type = PKT_DATA,
        .flags = WIRE_FLAG_RS_CAUCHY8,
        .sym_len = 64u,
        .msg_seq = 500u,
        .tag_seq = 1u,
        .tag = 7u,
        .total_bytes = 16u * 64u,
        .K = 16u,
        .sym_T = 64u,
        .esi = 7u,
    };
    memcpy(wpkt, &wh, sizeof(wh));
    rx_process_wire_pkt(rcomm, 1u, wpkt, sizeof(wpkt), false, 1200000ULL);
    if (slot->initial_missing_sys != 0u || (slot->inline_fec_bitmap[0] & (1u << 7u)) != 0u) {
        fprintf(stderr, "FAIL[17c]: wire sys during decode left missing=%u mask=0x%x\n", slot->initial_missing_sys,
                slot->inline_fec_bitmap[0]);
        ok = false;
    }

    /* simulate HARQ_IR_PARITY latched initial_missing_sys=2 without running decode (fec_repaired_bitmap==NULL) */
    slot->fec_repaired_bitmap = NULL;
    slot->rep_ir_requested = true;
    slot->sys_retx_requested = false;
    slot->initial_missing_sys = 2u;
    slot->rx_sys_cnt = 14u;
    bmp[4u >> 3u] &= (uint8_t)~(1u << (4u & 7u));
    bmp[9u >> 3u] &= (uint8_t)~(1u << (9u & 7u));
    rx_apply_direct_sys_sym(rcomm, slot, 0u, 4u, false, 1300000ULL);
    rx_apply_direct_sys_sym(rcomm, slot, 0u, 4u, false, 1350000ULL); /* duplicate must not decrement */
    wh.esi = 9u;
    memcpy(wpkt, &wh, sizeof(wh));
    rx_process_wire_pkt(rcomm, 1u, wpkt, sizeof(wpkt), false, 1400000ULL);
    if (slot->initial_missing_sys != 0u) {
        fprintf(stderr, "FAIL[17d]: originals after HARQ-IR left initial_missing_sys=%u\n", slot->initial_missing_sys);
        ok = false;
    }
    free(rcomm);
    return ok;
}

/* An all-active delay on eight of sixteen ports must survive feedback mirroring
 * without changing weights, even if one of the idle ports is recovering. */
static bool check_subset_feedback(uint8_t type)
{
    vxfec_send_comm_t *comm = calloc(1, sizeof(*comm));
    int fds[2];
    if (!comm || socketpair(AF_UNIX, SOCK_DGRAM, 0, fds) != 0) {
        free(comm);
        return false;
    }
    comm->num_ports = 16u;
    comm->ctrl_fd = fds[1];
    comm->connected = true;
    comm->cfg_epoch = vxf_sim_epoch();
    comm->next_msg_seq = 8u;
    harq_pacer_init(&comm->pacer, 1024 * 1024, 32 * 1024, 4 * 1024 * 1024, 25000000ULL, 500000000ULL, 1000000ULL, 1000ULL);
    swrr_ring_init(&comm->swrr_ring, comm->num_ports, 77u);
    comm->has_nonuniform_weights =
        swrr_ring_update_delay(&comm->swrr_ring, 1u << 15, 0u, 0u, &comm->loss_evicted_mask, 0u, 0u, false);
    uint32_t initial[SWRR_RING_MAX_PORTS];
    memcpy(initial, comm->swrr_ring.q_w, sizeof(initial));
    vxfec_tx_slot_t *req = &comm->tx_pool[0];
    *req = (vxfec_tx_slot_t){.comm = comm,
                             .msg_seq = 7u,
                             .in_use = true,
                             .wire_active = true,
                             .initial_tail_sent = true,
                             .tx_sys_cursor = 9u,
                             .K = 9u,
                             .sym_T = 1280u,
                             .total_bytes = 9u * 1280u};
    for (uint32_t p = 0u; p < 8u; p++)
        req->tx_qp_pkts[p] = 1u;
    req->tx_qp_pkts[0]++;
    comm->active_tx_mask = 1ULL;
    memset(comm->tx_seq_hash, -1, sizeof(comm->tx_seq_hash));
    tx_hash_insert(comm, 0u, req->msg_seq);

    vxfec_ctrl_pkt_t done = {.magic = VXFEC_NET_MAGIC,
                             .msg_seq = 7u,
                             .pkt_type = PKT_DONE,
                             .K = 9u,
                             .rx_pkts = 9u,
                             .flags = CTRL_FLAG_DELAY_MASK | CTRL_FLAG_TAIL_SEEN,
                             .ir_count = 0xffu};
    bool ok = true;
    if (type != PKT_DONE) {
        /* Queue the original and its mirror before DONE so no repair leaves the fixture. */
        struct {
            vxfec_ctrl_pkt_t ctrl;
            uint32_t missing;
        } msg = {.ctrl = done, .missing = 8u};
        msg.ctrl.pkt_type = type;
        msg.ctrl.rx_pkts = 8u;
        msg.ctrl.flags = CTRL_FLAG_DELAY_MASK;
        if (type == PKT_SACK)
            msg.ctrl.sack_cnt = 1u;
        if (type == PKT_HARQ_IR) {
            msg.ctrl.esi = req->K;
            msg.ctrl.ir_count = 1u;
            msg.ctrl.flags |= WIRE_FLAG_RS_CAUCHY8;
            msg.ctrl.dwell_us = 0xffu;
        }
        size_t len = type == PKT_SACK ? sizeof(msg) : sizeof(msg.ctrl);
        for (int i = 0; i < 2; i++)
            ok &= send(fds[0], &msg, len, 0) == (ssize_t)len;
    }
    for (int i = 0; i < 2; i++) {
        ok &= send(fds[0], &done, sizeof(done), 0) == (ssize_t)sizeof(done);
        if (!ok)
            break;
        (void)vxf_progress_send_comm(comm);
        ok &= req->done && !memcmp(initial, comm->swrr_ring.q_w, sizeof(initial));
    }
    if (type == PKT_WIN_ACK)
        ok &= req->win_rx_pkts == 8u;
    if (type == PKT_HARQ_IR || type == PKT_SACK)
        ok &= req->retx_or_ir_sent;
    if (!ok)
        fprintf(stderr, "FAIL: all-active delay or duplicate feedback changed weights for type %u\n", type);
    close(fds[0]);
    close(fds[1]);
    free(comm);
    return ok;
}

static bool check_reordered_uniform_loss(void)
{
    for (unsigned reverse = 0; reverse < 2; reverse++) {
        vxfec_send_comm_t *comm = calloc(1, sizeof(*comm));
        if (!comm)
            return false;
        comm->num_ports = 2u;
        swrr_ring_init(&comm->swrr_ring, 2u, 77u);
        vxfec_tx_slot_t loss = {.comm = comm, .msg_seq = 1u, .tx_qp_pkts = {10u, 10u}};
        vxfec_tx_slot_t clean = {.comm = comm, .msg_seq = 2u, .tx_qp_pkts = {1u, 0u}};
        uint16_t counts[] = {7u, 7u}, receipt[] = {1u, 0u};
        if (reverse)
            apply_port_feedback(&clean, 0u, receipt, sizeof(receipt), false, 1u);
        apply_port_feedback(&loss, 0u, counts, sizeof(counts), true, 1u);
        if (!reverse)
            apply_port_feedback(&clean, 0u, receipt, sizeof(receipt), false, 1u);
        bool ok = comm->swrr_ring.q_w[0] == comm->swrr_ring.q_w[1] && !comm->loss_evicted_mask;
        vxfec_tx_slot_t localized = {.comm = comm, .msg_seq = 3u, .tx_qp_pkts = {10u, 10u}};
        counts[1] = 10u;
        apply_port_feedback(&localized, 0u, counts, sizeof(counts), true, 1u);
        ok &= comm->swrr_ring.q_w[0] < comm->swrr_ring.q_w[1];
        free(comm);
        if (!ok) {
            fprintf(stderr, "FAIL: shared loss or localized loss misclassified (reordered=%u)\n", reverse);
            return false;
        }
    }
    return true;
}

static bool check_measured_reorder_grace(void)
{
    bool ok = true;
    vxfec_recv_comm_t *comm = calloc(1, sizeof(*comm));
    vxfec_rx_slot_t slot;
    if (!comm)
        return false;

    /* clean high-RTT link collapses grace to 50 us instead of waiting 35 ms */
    comm->num_ports = 1u;
    comm->peer_srtt_ns = 44000000ULL;
    uint64_t t0 = 1000000000ULL;
    if (rx_reorder_grace_ns(comm, t0) != 50000ULL) {
        fprintf(stderr, "FAIL[rg1]: clean 44ms RTT grace=%llu\n", (unsigned long long)rx_reorder_grace_ns(comm, t0));
        ok = false;
    }

    /* single-port, small-K post-tail lag adapts medium-RTT grace past the old 2 ms cap */
    comm->peer_srtt_ns = 12000000ULL;
    memset(&slot, 0, sizeof(slot));
    slot.K = 4u;
    slot.sys_bitmap = slot.inline_bitmap;
    slot.tail_seen = true;
    slot.tail_seen_ns = t0;
    comm->prev_rx_poll_ns = t0 + 4000000ULL;
    int64_t saved_qd = atomic_exchange(&vxf_cfg_target_qdelay_us, 0);
    rx_record_port_arrival_skew(comm, &slot, 0u, 1u, t0 + 4000000ULL);
    atomic_store(&vxf_cfg_target_qdelay_us, saved_qd);
    uint64_t g_med = rx_reorder_grace_ns(comm, t0 + 4000000ULL);
    if (slot.delay_port_mask != 0u || g_med != 5250000ULL) {
        fprintf(stderr, "FAIL[rg2]: single-port 12ms RTT 4ms lag grace=%llu mask=0x%x\n", (unsigned long long)g_med,
                slot.delay_port_mask);
        ok = false;
    }

    /* low-RTT high-jitter link extends cooldown up to 1.8 * srtt without multi-RTT DC stalls */
    comm->peer_srtt_ns = 4000000ULL;
    rx_reorder_peak_record(comm, 5000000ULL, t0 + 5000000ULL);
    uint64_t cool = rx_fb_cooldown_ns(comm, t0 + 5000000ULL);
    if (cool != 7200000ULL) {
        fprintf(stderr, "FAIL[rg3]: 4ms RTT + 5ms peak cooldown=%llu\n", (unsigned long long)cool);
        ok = false;
    }

    /* DC Clos 300 us RTT with a 1.5 ms congested elephant spine stays bounded by 0.8 * srtt */
    memset(&comm->reorder_peak, 0, sizeof(comm->reorder_peak));
    comm->num_ports = 8u;
    comm->peer_srtt_ns = 300000ULL;
    rx_reorder_peak_record(comm, 1500000ULL, t0);
    uint64_t g_dc = rx_reorder_grace_ns(comm, t0);
    uint64_t c_dc = rx_fb_cooldown_ns(comm, t0);
    if (g_dc != 240000ULL || c_dc != 540000ULL) {
        fprintf(stderr, "FAIL[rg3b]: DC 300us RTT + 1.5ms elephant grace=%llu cool=%llu\n", (unsigned long long)g_dc,
                (unsigned long long)c_dc);
        ok = false;
    }

    /* LEO+backup 25 ms skew clamps at 0.8 * srtt (28 ms), persists 1 bucket, decays after 2 */
    memset(&comm->reorder_peak, 0, sizeof(comm->reorder_peak));
    comm->num_ports = 4u;
    comm->peer_srtt_ns = 35000000ULL;
    rx_reorder_peak_record(comm, 25000000ULL, t0);
    if (rx_reorder_grace_ns(comm, t0 + VXFEC_REORDER_BUCKET_NS) != 28000000ULL) {
        fprintf(stderr, "FAIL[rg4a]: LEO 25ms skew grace after 1 bucket=%llu\n",
                (unsigned long long)rx_reorder_grace_ns(comm, t0 + VXFEC_REORDER_BUCKET_NS));
        ok = false;
    }
    if (rx_reorder_grace_ns(comm, t0 + 2ULL * VXFEC_REORDER_BUCKET_NS) != 50000ULL) {
        fprintf(stderr, "FAIL[rg4b]: LEO grace did not decay after 2 buckets=%llu\n",
                (unsigned long long)rx_reorder_grace_ns(comm, t0 + 2ULL * VXFEC_REORDER_BUCKET_NS));
        ok = false;
    }

    /* post-SACK straggler (< 0.75 * srtt) bootstraps grace without flagging delay_port_mask,
     * while a real SACK retransmission (~1 RTT or multi-round after SACK #2) must not poison reorder_peak */
    memset(&comm->reorder_peak, 0, sizeof(comm->reorder_peak));
    memset(&slot, 0, sizeof(slot));
    slot.K = 32u;
    slot.sys_bitmap = slot.inline_bitmap;
    slot.tail_seen = true;
    slot.tail_seen_ns = t0;
    slot.sys_retx_requested = true;
    slot.last_fb_ns = t0 + 250000ULL;
    comm->peer_srtt_ns = 40000000ULL;
    comm->prev_rx_poll_ns = t0 + 40250000ULL;
    rx_record_port_arrival_skew(comm, &slot, 1u, 2u, t0 + 40250000ULL);
    if (rx_reorder_peak_ns(comm, t0 + 40250000ULL) != 0u || slot.delay_port_mask != 0u) {
        fprintf(stderr, "FAIL[rg5a]: SACK retx poisoned peak=%llu mask=0x%x\n",
                (unsigned long long)rx_reorder_peak_ns(comm, t0 + 40250000ULL), slot.delay_port_mask);
        ok = false;
    }
    /* multi-round SACK: late retx from SACK #1 arriving right after SACK #2 must not poison peak */
    slot.last_fb_ns = t0 + 60250000ULL;
    comm->prev_rx_poll_ns = t0 + 62250000ULL;
    rx_record_port_arrival_skew(comm, &slot, 1u, 4u, t0 + 62250000ULL);
    if (rx_reorder_peak_ns(comm, t0 + 62250000ULL) != 0u || slot.delay_port_mask != 0u) {
        fprintf(stderr, "FAIL[rg5c]: multi-round SACK retx poisoned peak=%llu mask=0x%x\n",
                (unsigned long long)rx_reorder_peak_ns(comm, t0 + 62250000ULL), slot.delay_port_mask);
        ok = false;
    }
    slot.last_fb_ns = t0 + 250000ULL;
    comm->prev_rx_poll_ns = t0 + 25000000ULL;
    rx_record_port_arrival_skew(comm, &slot, 1u, 3u, t0 + 25000000ULL);
    if (rx_reorder_peak_ns(comm, t0 + 25000000ULL) != 25000000ULL || slot.delay_port_mask != 0u) {
        fprintf(stderr, "FAIL[rg5b]: post-SACK straggler peak=%llu mask=0x%x\n",
                (unsigned long long)rx_reorder_peak_ns(comm, t0 + 25000000ULL), slot.delay_port_mask);
        ok = false;
    }

    /* single-port low-RTT still records first_proactive_rx_ns before PKT_TAIL arrives */
    memset(&comm->reorder_peak, 0, sizeof(comm->reorder_peak));
    memset(&slot, 0, sizeof(slot));
    comm->num_ports = 1u;
    comm->peer_srtt_ns = 400000ULL;
    slot.K = 16u;
    slot.sys_bitmap = slot.inline_bitmap;
    comm->prev_rx_poll_ns = t0;
    rx_record_port_arrival_skew(comm, &slot, 0u, 16u, t0);
    comm->prev_rx_poll_ns = t0 + 200000ULL;
    rx_record_port_arrival_skew(comm, &slot, 0u, 15u, t0 + 200000ULL);
    if (slot.first_proactive_rx_ns != t0 || rx_reorder_peak_ns(comm, t0 + 200000ULL) != 200000ULL) {
        fprintf(stderr, "FAIL[rg5d]: single-port proactive_rx=%llu peak=%llu\n", (unsigned long long)slot.first_proactive_rx_ns,
                (unsigned long long)rx_reorder_peak_ns(comm, t0 + 200000ULL));
        ok = false;
    }
    comm->num_ports = 4u;

    /* post-DONE late original records lag even when sub-threshold */
    memset(&comm->reorder_peak, 0, sizeof(comm->reorder_peak));
    comm->peer_srtt_ns = 40000000ULL;
    comm->prev_rx_poll_ns = 0u;
    comm->last_rx_poll_ns = t0 + 1500000ULL;
    vxfec_recent_done_t *recent = record_missing_original(comm, 77u, 16u, 3u, 0u, 0u, 0u);
    recent->ref_ns = t0;
    (void)rx_record_post_done_arrival(comm, 77u, 1u, 3u, t0 + 1500000ULL);
    if (rx_reorder_peak_ns(comm, t0 + 1500000ULL) != 1500000ULL) {
        fprintf(stderr, "FAIL[rg6]: post-DONE sub-threshold peak=%llu\n",
                (unsigned long long)rx_reorder_peak_ns(comm, t0 + 1500000ULL));
        ok = false;
    }
    free(recent->missing_heap);
    free(comm);
    return ok;
}

int main(void)
{
    if (!check_legacy_sliced_generation(8191u) || !check_legacy_sliced_generation(8192u) ||
        !check_legacy_sliced_generation(16383u)) {
        fputs("FAIL: legacy sliced generation before or after the generation header\n", stderr);
        return 1;
    }
    puts("PASS: all 14 legacy sliced generation bits preserved for early and active RDMA writes");
    if (!check_cts_repair_arena(VXFEC_HELLO_SLICE) || !check_cts_repair_arena(VXFEC_VERBS_FEATURES)) {
        fputs("FAIL: repair arena did not match negotiated verbs features\n", stderr);
        return 1;
    }
    const uint8_t rq_codecs[] = {WIRE_FLAG_RQ_GF256, WIRE_FLAG_RQ_GF2};
    for (size_t i = 0; i < sizeof(rq_codecs); i++) {
        if (!check_direct_repairs(WIRE_FLAG_RS_CAUCHY8, rq_codecs[i]) || !check_direct_repairs(rq_codecs[i], rq_codecs[i])) {
            fprintf(stderr, "FAIL: direct repair handling across codec promotion (RQ flags %u)\n", rq_codecs[i]);
            return 1;
        }
    }
    puts("PASS: native codec direct repairs accepted and late RS8 repairs discarded after promotion");
    if (!check_rep_slot_quarantine()) {
        fputs("FAIL: released direct repair slot was reused before quarantine expired\n", stderr);
        return 1;
    }
    puts("PASS: released direct repair slots respect quarantine before reuse");
    if (!check_swrr_proto_invariants()) {
        fputs("FAIL: SWRR abort rotation, PKT_TAIL probe isolation, or single-credit probe watermarking failed\n", stderr);
        return 1;
    }
    puts("PASS: SWRR abort rotation, PKT_TAIL probe isolation, and single-credit probe watermarking");
    bool ok = true;
    ok &= check_pacer_standing_overflow();
    ok &= check_single_port_congestion();
    ok &= check_delay_credit();
    ok &= check_blackhole_receipt();
    ok &= check_reordered_uniform_loss();
    ok &= check_subset_feedback(PKT_DONE);
    ok &= check_subset_feedback(PKT_WIN_ACK);
    ok &= check_subset_feedback(PKT_SACK);
    ok &= check_subset_feedback(PKT_HARQ_IR);
    ok &= check_arrival_skew();
    ok &= check_path_probes();
    ok &= check_single_port_ir_loss();
#if VXFEC_ENABLE_SIM
    ok &= check_link_sim();
#endif
    ok &= check_subbatch_skew();
    ok &= check_rdma_skew_batch(false);
    ok &= check_rdma_skew_batch(true);
    ok &= check_late_original_feedback();
    ok &= check_adaptive_queue_delay();
    ok &= check_repair_qp_selection();
    ok &= check_reordered_receipts();
    ok &= check_late_done_replay();
    ok &= check_cached_done_receipts();
    ok &= check_done_order(false, false);
    ok &= check_done_order(false, true);
    ok &= check_done_order(true, false);
    ok &= check_done_order(true, true);
    ok &= check_tail_retry_done(false);
    ok &= check_tail_retry_done(true);
    ok &= check_status_only_done(1u);
    ok &= check_status_only_done(128u);
    ok &= check_passive_done_timing();
    ok &= check_rdma_completion_keys();
    ok &= check_recent_done_cache();
    ok &= check_skew_bucket_boundaries();
#if VXFEC_ENABLE_SIM
    ok &= check_asymmetric_link_sim();
#endif
    ok &= check_async_loss_reconciliation();
    ok &= check_measured_reorder_grace();
    if (!ok) {
        fputs("FAIL: multipath pacer, feedback, skew, RTO probe, or link simulation invariants failed\n", stderr);
        return 1;
    }
    puts("PASS: multipath pacer, feedback, skew, RTO probe, and link simulation invariants");
    return 0;
}
