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
    return 0;
}
