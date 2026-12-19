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
    req->tx_qp_pkts[0] = 1u;
    req->tx_qp_pkts[1] = 20u;
    req->tx_qp_pkts[2] = 20u;
    req->tx_qp_pkts[3] = 20u;
    uint16_t rx_round1[4] = {1u, 18u, 20u, 20u};
    tx_update_port_feedback(req, 0u, 0u, (const uint8_t *)rx_round1, sizeof(rx_round1), true, 1u);
    ok = ok && (comm->swrr_ring.w[0] == 2u);

    /* round 2 loss on port 2 with no new probe sent on port 0 must not re-credit port 0 */
    uint16_t rx_round2[4] = {1u, 18u, 19u, 20u};
    tx_update_port_feedback(req, 0u, 0u, (const uint8_t *)rx_round2, sizeof(rx_round2), true, 1u);
    /* final PKT_DONE with any_pkt_lost=true and same sent_0=1 must also not re-credit port 0 */
    tx_update_port_feedback(req, 0u, 0u, (const uint8_t *)rx_round2, sizeof(rx_round2), true, 1u);
    ok = ok && (comm->swrr_ring.w[0] == 2u);

    /* sending and delivering a genuine second probe on port 0 advances w[0] to 3 */
    req->tx_qp_pkts[0] = 2u;
    uint16_t rx_round3[4] = {2u, 18u, 19u, 20u};
    tx_update_port_feedback(req, 0u, 0u, (const uint8_t *)rx_round3, sizeof(rx_round3), true, 1u);
    ok = ok && (comm->swrr_ring.w[0] == 3u);

    close_loopback_udp_pair(tx_fds, rx_fds);
    free(comm);
    return ok;
}

static bool check_multipath_review_invariants(void)
{
    bool ok = true;

    /* 1) standing-overflow cut must not unsigned-underflow qdelay_ns - target_qdelay_ns */
    {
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
    }

    /* 2) single-port congestion classification requires heavy loss or sustained loss_ewma */
    {
        vxfec_send_comm_t *comm = calloc(1, sizeof(*comm));
        if (!comm)
            return false;
        comm->num_ports = 1u;
        vxfec_tx_slot_t *req = &comm->tx_pool[0];
        req->comm = comm;
        req->K = 128u;
        req->tx_qp_pkts[0] = 128u;
        bool is_ecmp = true, is_glob = true;
        tx_classify_port_congestion(req, 0u, NULL, 0u, true, 1u, 1u, &is_ecmp, &is_glob);
        if (is_ecmp || is_glob) {
            fprintf(stderr, "FAIL[2a]: is_ecmp=%d is_glob=%d\n", is_ecmp, is_glob);
            ok = false;
        }
        tx_classify_port_congestion(req, 0u, NULL, 0u, true, 16u, 1u, &is_ecmp, &is_glob);
        if (is_ecmp || !is_glob) {
            fprintf(stderr, "FAIL[2b]: is_ecmp=%d is_glob=%d\n", is_ecmp, is_glob);
            ok = false;
        }
        comm->loss_ewma = 0.12;
        tx_classify_port_congestion(req, 0u, NULL, 0u, true, 1u, 1u, &is_ecmp, &is_glob);
        if (is_ecmp || !is_glob) {
            fprintf(stderr, "FAIL[2c]: is_ecmp=%d is_glob=%d\n", is_ecmp, is_glob);
            ok = false;
        }
        free(comm);
    }

    /* 3) each per-port delay observation applies at most once per generation */
    {
        vxfec_send_comm_t *comm = calloc(1, sizeof(*comm));
        if (!comm)
            return false;
        comm->num_ports = 4u;
        swrr_ring_init(&comm->swrr_ring, 4u, 0ULL);
        vxfec_tx_slot_t *req = &comm->tx_pool[0];
        req->comm = comm;
        for (int i = 0; i < 4; i++)
            tx_update_ecn_delay_port_weights(req, 0u, 0u, 0x1u);
        if (comm->swrr_ring.w[0] != 8u) {
            fprintf(stderr, "FAIL[3a]: w[0]=%u\n", comm->swrr_ring.w[0]);
            ok = false;
        }
        swrr_ring_init(&comm->swrr_ring, 4u, 0ULL);
        req->win_delay_port_mask = 0u;
        for (int i = 0; i < 4; i++)
            tx_update_port_feedback_delay(req, 0u, 0u, 0x2u, NULL, 0u, false, 0u);
        if (comm->swrr_ring.w[1] != 8u) {
            fprintf(stderr, "FAIL[3b]: w[1]=%u\n", comm->swrr_ring.w[1]);
            ok = false;
        }
        free(comm);
    }

    /* 4) blackholed port revival requires explicit per-port receipt */
    {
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
        tx_update_port_feedback_delay(req, 0u, 0u, 0u, NULL, 0u, false, 0u);
        if ((comm->blackhole_mask & 0x1u) == 0u || comm->swrr_ring.w[0] != 0u) {
            fprintf(stderr, "FAIL[4a]: bh=0x%x w[0]=%u\n", comm->blackhole_mask, comm->swrr_ring.w[0]);
            ok = false;
        }
        /* explicit zero receipt on port 0 must not revive port 0 */
        uint16_t rx_zero[4] = {0u, 20u, 20u, 20u};
        tx_update_port_feedback_delay(req, 0u, 0u, 0u, (const uint8_t *)rx_zero, sizeof(rx_zero), false, 0u);
        if ((comm->blackhole_mask & 0x1u) == 0u || comm->swrr_ring.w[0] != 0u) {
            fprintf(stderr, "FAIL[4b]: bh=0x%x w[0]=%u\n", comm->blackhole_mask, comm->swrr_ring.w[0]);
            ok = false;
        }
        /* explicit receipt on port 0 revives it to probe weight 1 */
        uint16_t rx_hit[4] = {1u, 20u, 20u, 20u};
        tx_update_port_feedback_delay(req, 0u, 0u, 0u, (const uint8_t *)rx_hit, sizeof(rx_hit), false, 0u);
        if ((comm->blackhole_mask & 0x1u) != 0u || comm->swrr_ring.w[0] != 1u) {
            fprintf(stderr, "FAIL[4c]: bh=0x%x w[0]=%u\n", comm->blackhole_mask, comm->swrr_ring.w[0]);
            ok = false;
        }
        free(comm);
    }

    /* 5) arrival skew uses proven transmit order, survives fast tail, and ignores poll stalls */
    {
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
    }

    /* 6) stateless path probes: short transfers, progress-timed failover, no slot/staging/symbol side effects */
    {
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
        req->tx_qp_pkts[0] = 4u;
        req->tx_qp_pkts[1] = 20u;
        req->tx_qp_pkts[2] = 20u;
        req->tx_qp_pkts[3] = 20u;
        comm->port_dead_streak[0] = 2u;
        uint16_t rx_dead0[4] = {0u, 20u, 20u, 20u};
        tx_update_port_feedback_delay(req, 0u, 0u, 0u, (const uint8_t *)rx_dead0, sizeof(rx_dead0), true, 1u);
        if (comm->blackhole_mask != 0u || comm->swrr_ring.w[0] != 1u) {
            fprintf(stderr, "FAIL[6neg0]: unnegotiated peer evicted port 0 (bh=0x%x w0=%u)\n", comm->blackhole_mask,
                    comm->swrr_ring.w[0]);
            ok = false;
        }
        /* once VXFEC_HELLO_PATH_PROBE is negotiated, port 0 evicts to w=0 with a nonzero eviction epoch */
        comm->features = VXFEC_LOCAL_FEATURES;
        req->win_qp_lost[0] = 0u;
        tx_update_port_feedback_delay(req, 0u, 0u, 0u, (const uint8_t *)rx_dead0, sizeof(rx_dead0), true, 1u);
        if (comm->blackhole_mask != 0x1u || comm->swrr_ring.w[0] != 0u || comm->port_bh_epoch[0] == 0u) {
            fprintf(stderr, "FAIL[6neg1]: negotiated peer failed eviction (bh=0x%x w0=%u ep=%u)\n", comm->blackhole_mask,
                    comm->swrr_ring.w[0], comm->port_bh_epoch[0]);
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

        /* zero-byte send path in tx_drain_paced emits PKT_PATH_PROBE without inflating proactive repair stats */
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
        (void)tx_drain_paced(comm, mono_ns());
        uint64_t pro_after = atomic_load_explicit(&vxf_st_tx_proactive_rep_pkts, memory_order_relaxed);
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
            if (phdr.pkt_type != PKT_PATH_PROBE || phdr.sym_len != 0u || phdr.msg_seq != comm->port_bh_epoch[0] ||
                req->tx_qp_pkts[0] != 0u) {
                fprintf(stderr, "FAIL[6b]: type=%u sym_len=%u ep=%u/%u tx_qp_pkts=%u\n", phdr.pkt_type, phdr.sym_len, phdr.msg_seq,
                        comm->port_bh_epoch[0], req->tx_qp_pkts[0]);
                ok = false;
            }
            /* early probe on RX must not create a slot, allocate staging, or complete symbol 0 */
            rx_process_wire_pkt(rcomm, 0u, buf, (size_t)n, false, mono_ns());
            if (rcomm->active_slot_mask[0] != 0ULL) {
                fprintf(stderr, "FAIL[6c]: path probe created rx slot mask=0x%llx\n",
                        (unsigned long long)rcomm->active_slot_mask[0]);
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
            (void)sendto(tx_fds[2], &p2hdr, sizeof(p2hdr), 0, (const struct sockaddr *)&comm->peer_data[2],
                         sizeof(comm->peer_data[2]));
            vxf_rx_bg_peek_data_ports(rcomm);
            vxfec_ctrl_pkt_t p2ack;
            ssize_t p2n = recv(ctrl_rx_fd, &p2ack, sizeof(p2ack), MSG_DONTWAIT);
            if (p2n < (ssize_t)sizeof(p2ack) || p2ack.pkt_type != PKT_PATH_PROBE_ACK || p2ack.ecn_port_mask != (1u << 2u) ||
                p2ack.msg_seq != 77u) {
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
                uint32_t new_ep = ++comm->next_bh_epoch;
                comm->port_bh_epoch[0] = new_ep;
                (void)sendto(ctrl_tx_fd, ack0_buf, (size_t)ack0_n, 0, (const struct sockaddr *)&ctrl_addr, sizeof(ctrl_addr));
                (void)vxf_progress_send_comm(comm);
                if ((comm->blackhole_mask & 0x1u) == 0u || comm->swrr_ring.w[0] != 0u) {
                    fprintf(stderr, "FAIL[6stale]: stale ACK revived port 0 (bh=0x%x w0=%u)\n", comm->blackhole_mask,
                            comm->swrr_ring.w[0]);
                    ok = false;
                }
                /* matching epoch ACK revives port 0 from w=0 to w=1 */
                vxfec_ctrl_pkt_t fresh_ack;
                memcpy(&fresh_ack, ack0_buf, sizeof(fresh_ack));
                fresh_ack.msg_seq = new_ep;
                (void)sendto(ctrl_tx_fd, &fresh_ack, sizeof(fresh_ack), 0, (const struct sockaddr *)&ctrl_addr, sizeof(ctrl_addr));
                (void)vxf_progress_send_comm(comm);
                if ((comm->blackhole_mask & 0x1u) != 0u || comm->swrr_ring.w[0] != 1u) {
                    fprintf(stderr, "FAIL[6g]: fresh PKT_PATH_PROBE_ACK did not revive port 0 (bh=0x%x w0=%u)\n",
                            comm->blackhole_mask, comm->swrr_ring.w[0]);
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
    }

    /* 7) single-port IR loss excludes ir_slack and includes losses absorbed by received proactive repairs */
    {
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
        bool is_ecmp = false, is_glob = true;
        tx_classify_port_congestion(req, 0u, NULL, 0u, true, est_single, 1u, &is_ecmp, &is_glob);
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
        tx_classify_port_congestion(req, 0u, NULL, 0u, true, est_rep, 1u, &is_ecmp, &is_glob);
        if (est_rep != 12u || !is_glob) {
            fprintf(stderr, "FAIL[7b]: est_rep=%u is_glob=%d\n", est_rep, is_glob);
            ok = false;
        }
        free(comm);
    }

#if VXFEC_ENABLE_SIM
    /* 8) MMU simulator schedules departure at TX admission, preserves FIFO spacing, and restores link delay */
    {
        vxfec_nccl_set_link_delay_ns(123000ULL);
        if (vxf_sim_delay_ns() != 123000ULL) {
            fprintf(stderr, "FAIL[8a]: delay=%lu\n", (unsigned long)vxf_sim_delay_ns());
            ok = false;
        }
        /* admission-time scheduling: admit 2 packets at t_tx, poll late at t_tx+30us => remaining delay < base */
        vxfec_nccl_set_mmu_queue_sim(0x3u, 50000ULL, 1000ULL, 10000u, 0u);
        uint64_t t_admit = mono_ns();
        bool drop1 = vxf_sim_should_drop_port_data_sz(0u, 1250u); /* depart ~= t_admit + 10000 */
        bool drop2 = vxf_sim_should_drop_port_data_sz(0u, 1250u); /* depart ~= t_admit + 20000 */
        uint64_t late_rx = t_admit + 30000ULL;
        uint64_t ad1 = vxf_sim_port_delay_ns_sz(0u, late_rx, 1250u);
        uint64_t ad2 = vxf_sim_port_delay_ns_sz(0u, late_rx, 1250u);
        if (drop1 || drop2 || ad1 >= 50000ULL || ad2 != ad1 + 10000ULL) {
            fprintf(stderr, "FAIL[8admit]: drop1=%d drop2=%d ad1=%lu ad2=%lu\n", drop1, drop2, (unsigned long)ad1,
                    (unsigned long)ad2);
            ok = false;
        }

        /* direct-call fallback with tiny cap_b still preserves per-packet FIFO serialization and wire sizing */
        vxfec_nccl_set_mmu_queue_sim(0x3u, 50000ULL, 1000ULL, 1250u, 0u);
        if (vxf_sim_delay_ns() != 50000ULL) {
            fprintf(stderr, "FAIL[8b]: delay=%lu\n", (unsigned long)vxf_sim_delay_ns());
            ok = false;
        }

        uint64_t t0 = 100000000ULL;
        uint64_t d1 = vxf_sim_port_delay_ns_sz(0u, t0, 1250u); /* +10000 ns at 1000 Mbps */
        uint64_t d2 = vxf_sim_port_delay_ns_sz(0u, t0, 1250u); /* +20000 ns */
        uint64_t d3 = vxf_sim_port_delay_ns_sz(0u, t0, 5000u); /* +60000 ns */
        uint64_t d_clean = vxf_sim_port_delay_ns_sz(2u, t0, 5000u);
        if (d1 != 60000ULL || d2 != 70000ULL || d3 != 110000ULL || d_clean != 50000ULL) {
            fprintf(stderr, "FAIL[8c]: d1=%lu d2=%lu d3=%lu d_clean=%lu\n", (unsigned long)d1, (unsigned long)d2, (unsigned long)d3,
                    (unsigned long)d_clean);
            ok = false;
        }

        vxfec_nccl_set_mmu_queue_sim(0u, 0u, 0u, 0u, 0u);
        if (vxf_sim_delay_ns() != 123000ULL) {
            fprintf(stderr, "FAIL[8d]: restored delay=%lu\n", (unsigned long)vxf_sim_delay_ns());
            ok = false;
        }
        vxfec_nccl_set_link_delay_ns(0u);
    }
#endif

    /* 9) 64-packet sub-batch precedence detects K=256 mid-flight skew while preserving wide-batch guard */
    {
        vxfec_recv_comm_t *comm = calloc(1, sizeof(*comm));
        if (!comm)
            return false;
        comm->num_ports = 4u;
        vxfec_rx_slot_t *slot = &comm->slots[0];
        slot->active = true;
        slot->K = 256u;
        slot->sys_bitmap = slot->inline_bitmap;
        slot->subbatch64_seen = true;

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

        /* if wide_batch_seen is set (no WIRE_FLAG_SUBBATCH64), K=256 falls back to 512-packet guard */
        memset(slot, 0, sizeof(*slot));
        slot->active = true;
        slot->K = 256u;
        slot->sys_bitmap = slot->inline_bitmap;
        slot->subbatch64_seen = true;
        slot->wide_batch_seen = true;
        comm->prev_rx_poll_ns = 10000000ULL;
        rx_record_port_arrival_skew(comm, slot, 0u, 100u, 10000000ULL);
        comm->prev_rx_poll_ns = 12500000ULL;
        rx_record_port_arrival_skew(comm, slot, 2u, 5u, 12500000ULL);
        if (slot->delay_port_mask != 0u) {
            fprintf(stderr, "FAIL[9c]: wide-batch guard broken mask=0x%x\n", slot->delay_port_mask);
            ok = false;
        }
        free(comm);
    }

    /* 10) post-PKT_DONE late-arrival port-lag attribution, deduplication, RDMA token survival, and loss_ewma reconciliation */
    {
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
        comm->active_tx_mask = 1ULL;
        memset(comm->tx_seq_hash, -1, sizeof(comm->tx_seq_hash));
        tx_hash_insert(comm, 0u, 101u);

        uint32_t c_idx = 101u & (VXFEC_RECENT_DONE_CACHE - 1u);
        rcomm->recent_done_seq[c_idx] = 101u;
        rcomm->recent_done_tag[c_idx] = 11u;
        rcomm->recent_done_rdma_key[c_idx] = pack_rdma_done_key(0u, 1u, 0u);
        rcomm->recent_done_missing[c_idx] = calloc(16u, 1u);
        rcomm->recent_done_missing_k[c_idx] = 128u;
        rcomm->recent_done_missing[c_idx][17u >> 3u] |= (uint8_t)(1u << (17u & 7u));
        rcomm->recent_done_missing[c_idx][91u >> 3u] |= (uint8_t)(1u << (91u & 7u));
        rx_record_done(rcomm, 101u, 128u, 2u, 0u, 128u, 0u, 0u, 10000000ULL, false);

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
            fprintf(stderr, "FAIL[10a]: done=%d loss_ewma=%g nonunif=%d\n", treq->done, comm->loss_ewma,
                    comm->has_nonuniform_weights);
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
        if (rcomm->done_delay_mask[101u & (VXFEC_DONE_RING - 1u)] != 0u || comm->has_nonuniform_weights ||
            comm->loss_ewma < 0.015) {
            fprintf(stderr, "FAIL[10b]: dup pre-done esi flagged mask=0x%x nonunif=%d ewma=%g\n",
                    rcomm->done_delay_mask[101u & (VXFEC_DONE_RING - 1u)], comm->has_nonuniform_weights, comm->loss_ewma);
            ok = false;
        }

        /* genuine late missing esi=17 on port 2 flags port 2 once, clears dead_streak, and halves loss_ewma */
        comm->port_dead_streak[2] = 2u;
        dh.esi = 17u;
        memcpy(dpkt, &dh, sizeof(dh));
        rcomm->prev_rx_poll_ns = 13000000ULL;
        rx_process_wire_pkt(rcomm, 2u, dpkt, sizeof(dpkt), false, 13000000ULL);
        (void)vxf_progress_send_comm(comm);
        uint16_t halved_w2 = comm->swrr_ring.w[2];
        if (!comm->has_nonuniform_weights || halved_w2 >= init_w2 || comm->port_dead_streak[2] != 0u || comm->loss_ewma < 0.0075 ||
            comm->loss_ewma > 0.0080) {
            fprintf(stderr, "FAIL[10c]: nonunif=%d w2=%u/%u streak=%u ewma=%g\n", comm->has_nonuniform_weights, halved_w2, init_w2,
                    comm->port_dead_streak[2], comm->loss_ewma);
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
            fprintf(stderr, "FAIL[10e]: late RDMA_WRITE_WITH_IMM w2=%u/%u ewma=%g\n", comm->swrr_ring.w[2], halved_w2,
                    comm->loss_ewma);
            ok = false;
        }

        for (uint32_t ci = 0u; ci < VXFEC_RECENT_DONE_CACHE; ci++)
            free(rcomm->recent_done_missing[ci]);
        close(ctrl_tx_fd);
        close(ctrl_rx_fd);
        free(rcomm);
        free(comm);
    }

    /* 11) RTT-adaptive auto_target_qdelay and rx_skew_thresh_ns preserve explicit VXFEC_NCCL_TARGET_QDELAY_US overrides */
    {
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
    }

    /* 12) direct RDMA repair slot allocation honors target QP (never lands on evicted QPs) */
    {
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
    }

    /* 13) late PKT_DONE replay requires fresh post-eviction evidence and ages EWMA corrections */
    {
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
        comm->port_dead_streak[2] = 3u;
        comm->port_dead_seq[2] = 12u;
        comm->port_bh_since_seq[2] = 12u;
        comm->blackhole_mask = (1u << 2u);
        comm->has_nonuniform_weights =
            swrr_ring_update_delay(&comm->swrr_ring, 0u, 0u, 0u, &comm->loss_evicted_mask, 0u, comm->blackhole_mask, false);
        comm->blackhole_mask = comm->swrr_ring.blackhole_mask;

        /* retired pre-eviction gen 10, eviction gen 12, post-eviction gen 14 (already had port 2), post-eviction gen 15 */
        comm->retired_done_seq[10u] = 10u;
        comm->retired_done_seq[12u] = 12u;
        comm->retired_done_seq[14u] = 14u;
        comm->retired_delay_mask[14u] = (1u << 2u);
        comm->retired_done_seq[15u] = 15u;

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
        tx_update_port_feedback_delay(&active_pre, 0u, 0u, 0u, (const uint8_t *)rx_pre, sizeof(rx_pre), false, 1u);
        if (comm->blackhole_mask != (1u << 2u) || comm->swrr_ring.w[2] != 0u || comm->port_dead_streak[2] != 3u) {
            fprintf(stderr, "FAIL[13a0]: active pre-eviction (!has_loss) revived bh=0x%x w2=%u streak=%u\n", comm->blackhole_mask,
                    comm->swrr_ring.w[2], comm->port_dead_streak[2]);
            ok = false;
        }
        uint16_t rx_pre_loss[4] = {2u, 4u, 4u, 4u};
        tx_update_port_feedback_delay(&active_pre, 0u, 0u, 0u, (const uint8_t *)rx_pre_loss, sizeof(rx_pre_loss), true, 1u);
        if (comm->blackhole_mask != (1u << 2u) || comm->swrr_ring.w[2] != 0u || comm->port_dead_streak[2] != 3u) {
            fprintf(stderr, "FAIL[13a1]: active pre-eviction (has_loss) revived bh=0x%x w2=%u streak=%u\n", comm->blackhole_mask,
                    comm->swrr_ring.w[2], comm->port_dead_streak[2]);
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
        if (comm->blackhole_mask != (1u << 2u) || comm->port_dead_streak[2] != 3u) {
            fprintf(stderr, "FAIL[13a]: stale replay revived bh=0x%x streak=%u\n", comm->blackhole_mask, comm->port_dead_streak[2]);
            ok = false;
        }

        /* post-eviction seq 15 with newly delayed bit 2 MUST revive port 2 */
        cp.msg_seq = 15u;
        cp.ir_count = (1u << 2u);
        (void)sendto(ctrl_tx_fd, &cp, sizeof(cp), 0, (struct sockaddr *)&ctrl_rx_addr, sizeof(ctrl_rx_addr));
        (void)vxf_progress_send_comm(comm);
        if (comm->blackhole_mask != 0u || comm->port_dead_streak[2] != 0u) {
            fprintf(stderr, "FAIL[13b]: fresh post-eviction replay did not revive bh=0x%x streak=%u\n", comm->blackhole_mask,
                    comm->port_dead_streak[2]);
            ok = false;
        }

        /* re-evict port 2 at seq=16 and confirm active post-eviction gen seq=17 revives it */
        comm->port_dead_streak[2] = 3u;
        comm->port_bh_since_seq[2] = 16u;
        comm->blackhole_mask = (1u << 2u);
        comm->has_nonuniform_weights =
            swrr_ring_update_delay(&comm->swrr_ring, 0u, 0u, 0u, &comm->loss_evicted_mask, 0u, comm->blackhole_mask, false);
        comm->blackhole_mask = comm->swrr_ring.blackhole_mask;
        vxfec_tx_slot_t active_post;
        memset(&active_post, 0, sizeof(active_post));
        active_post.comm = comm;
        active_post.msg_seq = 17u;
        for (uint32_t q = 0u; q < 4u; q++)
            active_post.tx_qp_pkts[q] = 4u;
        tx_update_port_feedback_delay(&active_post, 0u, 0u, 0u, (const uint8_t *)rx_pre, sizeof(rx_pre), false, 1u);
        if (comm->blackhole_mask != 0u || comm->port_dead_streak[2] != 0u) {
            fprintf(stderr, "FAIL[13b1]: active post-eviction gen did not revive bh=0x%x streak=%u\n", comm->blackhole_mask,
                    comm->port_dead_streak[2]);
            ok = false;
        }

        /* pre-recovery loss reports (seq=10,11,12 < revive_seq=17) must NOT rebuild dead_streak or re-evict port 2 */
        uint16_t rx_p2_zero[4] = {4u, 4u, 0u, 4u};
        for (uint32_t s_old = 10u; s_old <= 12u; s_old++) {
            vxfec_tx_slot_t stale_loss;
            memset(&stale_loss, 0, sizeof(stale_loss));
            stale_loss.comm = comm;
            stale_loss.msg_seq = s_old;
            for (uint32_t q = 0u; q < 4u; q++)
                stale_loss.tx_qp_pkts[q] = 4u;
            tx_update_port_feedback_delay(&stale_loss, 0u, 0u, 0u, (const uint8_t *)rx_p2_zero, sizeof(rx_p2_zero), true, 1u);
        }
        if (comm->blackhole_mask != 0u || comm->port_dead_streak[2] != 0u) {
            fprintf(stderr, "FAIL[13b2]: pre-recovery loss rebuilt dead_streak bh=0x%x streak=%u\n", comm->blackhole_mask,
                    comm->port_dead_streak[2]);
            ok = false;
        }
        /* post-recovery loss reports (seq=18,19,20 > revive_seq=17) DO rebuild dead_streak and re-evict port 2 */
        for (uint32_t s_new = 18u; s_new <= 20u; s_new++) {
            vxfec_tx_slot_t fresh_loss;
            memset(&fresh_loss, 0, sizeof(fresh_loss));
            fresh_loss.comm = comm;
            fresh_loss.msg_seq = s_new;
            for (uint32_t q = 0u; q < 4u; q++)
                fresh_loss.tx_qp_pkts[q] = 4u;
            tx_update_port_feedback_delay(&fresh_loss, 0u, 0u, 0u, (const uint8_t *)rx_p2_zero, sizeof(rx_p2_zero), true, 1u);
        }
        if (comm->blackhole_mask != (1u << 2u) || comm->port_dead_streak[2] != 3u) {
            fprintf(stderr, "FAIL[13b3]: post-recovery loss did not re-evict bh=0x%x streak=%u\n", comm->blackhole_mask,
                    comm->port_dead_streak[2]);
            ok = false;
        }
        comm->blackhole_mask = 0u;
        comm->port_dead_streak[2] = 0u;
        comm->port_bh_since_seq[2] = 0u;
        comm->port_revive_seq[2] = 0u;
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
    }

    /* 14) CTS token reuse invalidation and newest-seq selection in rx_try_post_done_rdma_imm */
    {
        vxfec_recv_comm_t *rcomm = calloc(1, sizeof(*rcomm));
        if (!rcomm)
            return false;
        rcomm->cookie = 0x77b1u;
        rcomm->num_ports = 4u;
        rcomm->ctrl_fd = -1;
        rcomm->peer_srtt_ns = 200000ULL;

        /* populate msg_seq=201 with (rslot=0, token=1, gen=0), missing esi=5 */
        uint32_t c201 = 201u & (VXFEC_RECENT_DONE_CACHE - 1u);
        rcomm->recent_done_seq[c201] = 201u;
        rcomm->recent_done_rdma_key[c201] = pack_rdma_done_key(0u, 1u, 0u);
        rcomm->recent_done_missing[c201] = calloc(8u, 1u);
        rcomm->recent_done_missing_k[c201] = 64u;
        rcomm->recent_done_missing[c201][5u >> 3u] |= (uint8_t)(1u << (5u & 7u));
        rx_record_done(rcomm, 201u, 64u, 1u, 0u, 64u, 0u, 0u, 1000000ULL, false);

        /* invalidating unrelated token=2 preserves token=1 */
        rx_invalidate_rdma_done_token(rcomm, 0u, 2u);
        if (rcomm->recent_done_rdma_key[c201] == 0u) {
            fprintf(stderr, "FAIL[14a]: unrelated token invalidation cleared token=1\n");
            ok = false;
        }
        /* reusing token=1 clears old entry so stale imm cannot alter done_lost[201] */
        rx_invalidate_rdma_done_token(rcomm, 0u, 1u);
        rcomm->prev_rx_poll_ns = 3000000ULL;
        rx_try_post_done_rdma_imm(rcomm, 1u, 0u, 1u, 0u, 5u, 3000000ULL);
        uint32_t lost201 = 99u;
        if (rcomm->recent_done_rdma_key[c201] != 0u ||
            !rx_comm_was_done(rcomm, 201u, &lost201, NULL, NULL, NULL, NULL, NULL, NULL) || lost201 != 1u) {
            fprintf(stderr, "FAIL[14b]: reused token matched stale entry key=0x%x lost201=%u\n", rcomm->recent_done_rdma_key[c201],
                    lost201);
            ok = false;
        }

        /* duplicate key at lower index (older seq=210) and higher index (newer seq=220): must pick newest seq=220 */
        uint32_t c210 = 210u & (VXFEC_RECENT_DONE_CACHE - 1u);
        uint32_t c220 = 220u & (VXFEC_RECENT_DONE_CACHE - 1u);
        uint32_t k4 = pack_rdma_done_key(0u, 4u, 0u);
        rcomm->recent_done_seq[c210] = 210u;
        rcomm->recent_done_rdma_key[c210] = k4;
        rcomm->recent_done_missing[c210] = calloc(8u, 1u);
        rcomm->recent_done_missing_k[c210] = 64u;
        rcomm->recent_done_missing[c210][7u >> 3u] |= (uint8_t)(1u << (7u & 7u));
        rx_record_done(rcomm, 210u, 64u, 1u, 0u, 64u, 0u, 0u, 1000000ULL, false);
        rcomm->recent_done_seq[c220] = 220u;
        rcomm->recent_done_rdma_key[c220] = k4;
        rcomm->recent_done_missing[c220] = calloc(8u, 1u);
        rcomm->recent_done_missing_k[c220] = 64u;
        rcomm->recent_done_missing[c220][7u >> 3u] |= (uint8_t)(1u << (7u & 7u));
        rx_record_done(rcomm, 220u, 64u, 1u, 0u, 64u, 0u, 0u, 1000000ULL, false);

        rx_try_post_done_rdma_imm(rcomm, 2u, 0u, 4u, 0u, 7u, 3000000ULL);
        uint32_t lost210 = 99u, lost220 = 99u;
        (void)rx_comm_was_done(rcomm, 210u, &lost210, NULL, NULL, NULL, NULL, NULL, NULL);
        (void)rx_comm_was_done(rcomm, 220u, &lost220, NULL, NULL, NULL, NULL, NULL, NULL);
        if (lost210 != 1u || lost220 != 0u) {
            fprintf(stderr, "FAIL[14c]: expected newest seq=220 updated (lost210=%u lost220=%u)\n", lost210, lost220);
            ok = false;
        }

        /* full 14-bit sliced gen_idx (>= 64, e.g. 10000) is preserved in recent_done_rdma_key */
        uint32_t c230 = 230u & (VXFEC_RECENT_DONE_CACHE - 1u);
        rcomm->recent_done_seq[c230] = 230u;
        rcomm->recent_done_rdma_key[c230] = pack_rdma_done_key(3u, 5u, 10000u);
        rcomm->recent_done_missing[c230] = calloc(8u, 1u);
        rcomm->recent_done_missing_k[c230] = 64u;
        rcomm->recent_done_missing[c230][9u >> 3u] |= (uint8_t)(1u << (9u & 7u));
        rx_record_done(rcomm, 230u, 64u, 1u, 0u, 64u, 0u, 0u, 1000000ULL, false);
        rx_try_post_done_rdma_imm(rcomm, 1u, 3u, 5u, 10000u, 9u, 3000000ULL);
        uint32_t lost230 = 99u;
        (void)rx_comm_was_done(rcomm, 230u, &lost230, NULL, NULL, NULL, NULL, NULL, NULL);
        rx_invalidate_rdma_done_token(rcomm, 3u, 5u);
        if (lost230 != 0u || rcomm->recent_done_rdma_key[c230] != 0u) {
            fprintf(stderr, "FAIL[14d]: high gen_idx=10000 failed (lost230=%u key=0x%x)\n", lost230,
                    rcomm->recent_done_rdma_key[c230]);
            ok = false;
        }

        /* full generation coverage for K > 1024 (e.g. K=2048, late original esi=1500) */
        uint32_t c240 = 240u & (VXFEC_RECENT_DONE_CACHE - 1u);
        rcomm->recent_done_seq[c240] = 240u;
        rcomm->recent_done_missing[c240] = calloc(2048u / 8u, 1u);
        rcomm->recent_done_missing_k[c240] = 2048u;
        rcomm->recent_done_missing[c240][1500u >> 3u] |= (uint8_t)(1u << (1500u & 7u));
        rx_record_done(rcomm, 240u, 2048u, 1u, 0u, 2048u, 0u, 0u, 1000000ULL, false);
        uint32_t lost240 = 99u, dmask240 = 0u;
        bool lchg240 = false;
        bool flagged240 = rx_record_post_done_arrival(rcomm, 240u, 3u, 1500u, 3000000ULL, &lost240, &dmask240, &lchg240);
        if (!flagged240 || !lchg240 || lost240 != 0u || dmask240 != (1u << 3u)) {
            fprintf(stderr, "FAIL[14e]: K=2048 esi=1500 failed (flag=%d chg=%d lost=%u mask=0x%x)\n", flagged240, lchg240, lost240,
                    dmask240);
            ok = false;
        }
        for (uint32_t ci = 0u; ci < VXFEC_RECENT_DONE_CACHE; ci++)
            free(rcomm->recent_done_missing[ci]);
        free(rcomm);
    }

    /* 15) skew bucket min_step requires a full transmit-batch ESI gap (ceiling division) */
    {
        vxfec_recv_comm_t *rcomm = calloc(1, sizeof(*rcomm));
        if (!rcomm)
            return false;
        rcomm->num_ports = 4u;
        rcomm->peer_srtt_ns = 200000ULL;

        /* case A: K=640, max_batch=64 => span=40; esi 39 (b=0) vs esi 80 (b=2) has gap=41 < 64 => must NOT flag */
        vxfec_rx_slot_t slot;
        memset(&slot, 0, sizeof(slot));
        slot.K = 640u;
        slot.subbatch64_seen = true;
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
        slot.subbatch64_seen = true;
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
    }

#if VXFEC_ENABLE_SIM
    /* 16) backup-path non-admitted delay, non-MMU drop ordering, and full-ring 1-to-1 MMU serialization */
    {
        /* A: pure asymmetric mode preserves backup delay for non-admitted packets (e.g. PKT_TAIL) */
        vxfec_nccl_set_mmu_queue_sim(0u, 0u, 0u, 0u, 0u);
        vxfec_nccl_set_asymmetric_link_sim(0x1u, 150000ULL, 2000000ULL, 0u, 0u, 0u);
        uint64_t t_now = mono_ns();
        uint64_t d_backup = vxf_sim_port_delay_ns_ex(1u, t_now, 40u, false);
        uint64_t d_primary = vxf_sim_port_delay_ns_ex(0u, t_now, 40u, false);
        if (d_backup != 2000000ULL || d_primary != 150000ULL) {
            fprintf(stderr, "FAIL[16a]: asym non-admitted backup=%lu primary=%lu\n", (unsigned long)d_backup,
                    (unsigned long)d_primary);
            ok = false;
        }
        vxfec_nccl_set_asymmetric_link_sim(0u, 0u, 0u, 0u, 0u, 0u);

        /* B: non-MMU drop must NOT push to depart FIFO or advance tail; pop_mmu=false must return base_ns */
        vxfec_nccl_set_mmu_queue_sim(0x1u, 100000ULL, 100ULL, 0u, 1328u);
        vxfec_nccl_set_fault_injection(1000000u, 1u, false);
        bool dropped = vxf_sim_should_drop_port_data_sz(0u, 1328u);
        vxfec_nccl_set_fault_injection(0u, 1u, false);
        if (!dropped) {
            fprintf(stderr, "FAIL[16b]: expected 100%% non-MMU drop\n");
            ok = false;
        }
        /* if the dropped packet had entered the FIFO or advanced tail, a fresh admitted packet would queue behind it */
        uint64_t t_admit = mono_ns();
        bool drop1 = vxf_sim_should_drop_port_data_sz(0u, 1328u);
        uint64_t d_nonpop = vxf_sim_port_delay_ns_ex(0u, t_admit, 40u, false);
        uint64_t d_admit = vxf_sim_port_delay_ns_ex(0u, t_admit, 1328u, true);
        /* 1328B @ 100 Mbps = 106.24 us + 100 us base = ~206 us (if doubled by orphan, would be >300 us) */
        if (drop1 || d_nonpop != 100000ULL || d_admit < 190000ULL || d_admit > 260000ULL) {
            fprintf(stderr, "FAIL[16c]: drop1=%d nonpop=%lu admit=%lu\n", drop1, (unsigned long)d_nonpop, (unsigned long)d_admit);
            ok = false;
        }

        /* C: local-peer depart FIFO preserves all 1024 entries regardless of wall-clock time and drops overflow */
        vxfec_nccl_set_mmu_queue_sim(0x1u, 50000ULL, 10000ULL, 0u, 1250u); /* 1250B @ 10 Gbps = 1 us each */
        uint64_t t_ring = mono_ns();
        uint32_t admitted = 0u;
        for (uint32_t i = 0u; i < 1024u; i++) {
            if (!vxf_sim_should_drop_port_data_ex(0u, 1250u, true))
                admitted++;
        }
        /* even after wall-clock passes depart_ns, unconsumed local-peer timestamps stay intact until RX pops them */
        bool overflow_drop = vxf_sim_should_drop_port_data_ex(0u, 1250u, true);
        uint64_t prev_d = 0u;
        bool mono_ok = true;
        for (uint32_t i = 0u; i < admitted; i++) {
            uint64_t d = vxf_sim_port_delay_ns_ex(0u, t_ring, 1250u, true);
            if (i > 0u && d < prev_d)
                mono_ok = false;
            prev_d = d;
        }
        if (admitted != 1024u || !overflow_drop || !mono_ok) {
            fprintf(stderr, "FAIL[16d]: admitted=%u overflow_drop=%d mono=%d\n", admitted, overflow_drop, mono_ok);
            ok = false;
        }

        /* D: cross-process peer (record_depart=false) never fills or wedges local depart FIFO; cookie refcount works */
        vxfec_nccl_set_mmu_queue_sim(0x1u, 50000ULL, 10000ULL, 0u, 1250u);
        uint32_t remote_ok = 0u;
        for (uint32_t i = 0u; i < 2048u; i++) {
            if (!vxf_sim_should_drop_port_data_ex(0u, 1250u, false))
                remote_ok++;
        }
        vxf_sim_register_local_rx_cookie(0x445566u);
        vxf_sim_register_local_rx_cookie(0x445566u);
        bool has1 = vxf_sim_has_local_rx_cookie(0x445566u);
        vxf_sim_unregister_local_rx_cookie(0x445566u);
        bool has2 = vxf_sim_has_local_rx_cookie(0x445566u);
        vxf_sim_unregister_local_rx_cookie(0x445566u);
        bool has3 = vxf_sim_has_local_rx_cookie(0x445566u);
        if (remote_ok != 2048u || !has1 || !has2 || has3) {
            fprintf(stderr, "FAIL[16e]: remote_ok=%u cookies=(%d,%d,%d)\n", remote_ok, has1, has2, has3);
            ok = false;
        }
        vxfec_nccl_set_mmu_queue_sim(0u, 0u, 0u, 0u, 0u);
    }
#endif

    /* 17) originals arriving during async FEC decode or after HARQ-IR request clear pending loss */
    {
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
        slot->fec_repaired_k = 16u;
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
        slot->fec_repaired_k = 0u;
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
    }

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
    if (!check_multipath_review_invariants()) {
        fputs("FAIL: multipath pacer, feedback, skew, RTO probe, or MMU simulator invariants failed\n", stderr);
        return 1;
    }
    puts("PASS: multipath pacer, feedback, skew, RTO probe, and MMU simulator invariants");
    return 0;
}
