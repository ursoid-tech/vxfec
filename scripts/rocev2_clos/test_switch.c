#define _GNU_SOURCE
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <sys/socket.h>

static ssize_t scripted_recvmsg(int, struct msghdr *, int);
static ssize_t scripted_sendto(int, const void *, size_t, int, const struct sockaddr *, socklen_t);
static int scripted_getsockopt(int, int, int, void *, socklen_t *);
#define main clos_switch_main
#define recvmsg scripted_recvmsg
#define sendto scripted_sendto
#define getsockopt scripted_getsockopt
#include "clos_switch.c"
#undef main
#undef recvmsg
#undef sendto
#undef getsockopt

enum send_mode { SEND_OK, SEND_AGAIN, SEND_INTERRUPT, SEND_SHORT, SEND_BAD_FD };
static enum send_mode mode;
static unsigned send_calls;
static unsigned socket_drop_sample;
static bool statistics_error;
static unsigned rx_ready_pkts;
static size_t rx_wire_len;
static uint16_t rx_udp_dport;

static ssize_t scripted_recvmsg(int fd, struct msghdr *msg, int flags)
{
    (void)fd;
    (void)flags;
    if (rx_ready_pkts == 0u) {
        errno = EAGAIN;
        return -1;
    }
    rx_ready_pkts--;
    size_t total = sizeof(struct virtio_net_hdr) + rx_wire_len;
    assert(msg->msg_iovlen == 1 && msg->msg_iov[0].iov_len >= total);
    uint8_t *buf = (uint8_t *)msg->msg_iov[0].iov_base;
    memset(buf, 0, total);
    if (msg->msg_name && msg->msg_namelen >= sizeof(struct sockaddr_ll))
        memset(msg->msg_name, 0, sizeof(struct sockaddr_ll));
    struct ethhdr *eth = (struct ethhdr *)(buf + sizeof(struct virtio_net_hdr));
    eth->h_proto = htons(ETH_P_IP);
    struct iphdr *iph = (struct iphdr *)((uint8_t *)eth + sizeof(*eth));
    iph->version = 4u;
    iph->ihl = 5u;
    iph->tos = IPTOS_ECN_ECT0;
    iph->tot_len = htons((uint16_t)(rx_wire_len - sizeof(*eth)));
    iph->protocol = IPPROTO_UDP;
    uint16_t dport_be = htons(rx_udp_dport);
    memcpy((uint8_t *)iph + sizeof(*iph) + 2u, &dport_be, sizeof(dport_be));
    msg->msg_flags = 0;
    return (ssize_t)total;
}

static ssize_t scripted_sendto(int fd, const void *data, size_t len, int flags, const struct sockaddr *address, socklen_t size)
{
    (void)fd;
    (void)data;
    (void)flags;
    (void)address;
    (void)size;
    send_calls++;
    if (mode == SEND_AGAIN) {
        errno = EAGAIN;
        return -1;
    }
    if (mode == SEND_INTERRUPT && send_calls == 1) {
        errno = EINTR;
        return -1;
    }
    if (mode == SEND_BAD_FD) {
        errno = EBADF;
        return -1;
    }
    return mode == SEND_SHORT ? (ssize_t)len - 1 : (ssize_t)len;
}

static int scripted_getsockopt(int fd, int level, int option, void *value, socklen_t *size)
{
    (void)fd;
    assert(level == SOL_PACKET && option == PACKET_STATISTICS && *size == sizeof(struct tpacket_stats));
    if (statistics_error) {
        errno = EBADF;
        return -1;
    }
    *(struct tpacket_stats *)value = (struct tpacket_stats){.tp_drops = socket_drop_sample};
    socket_drop_sample = 0; /* kernel resets the sample on read */
    return 0;
}

int main(void)
{
    switch_pkt_t packet = {.len = 70, .wire_len = 60};
    for (int kind = SEND_OK; kind <= SEND_BAD_FD; kind++) {
        mode = kind;
        send_calls = 0;
        switch_port_q_t q = {
            .ring = &packet, .cnt = 1, .q_bytes = 60, .tokens_bytes = 65536, .burst_cap_bytes = 65536, .last_ns = 100};
        bool ok = tx_from_queue(1, 1, &q, 100);
        if (mode == SEND_OK || mode == SEND_INTERRUPT) {
            assert(ok && q.cnt == 0 && q.q_bytes == 0 && q.tx_pkts == 1 && q.tx_bytes == 60);
            assert(q.tx_errors == 0 && send_calls == (mode == SEND_INTERRUPT ? 2u : 1u));
        } else {
            assert(q.cnt == 1 && q.q_bytes == 60 && q.tx_pkts == 0 && q.tokens_bytes == 65536);
            assert(ok == (mode == SEND_AGAIN));
            assert(q.tx_errors == (mode == SEND_AGAIN ? 0u : 1u));
        }
    }
    switch_port_q_t q = {.tail_drops = 4, .ecn_marks = 3};
    assert(invalid_events(&q) == 0); /* intentional MMU loss/ECN remains valid */
    socket_drop_sample = 3;
    assert(!sample_socket_drops(1, &q) && q.socket_drops == 3);
    assert(sample_socket_drops(1, &q) && q.socket_drops == 3 && invalid_events(&q) == 3);
    statistics_error = true;
    assert(!sample_socket_drops(1, &q) && q.rx_errors == 1);

    /* 950 Mbps steady RoCEv2 into 1 Gbps / 160 KiB MMU / 96 KiB ECN with 1.5 ms wire delay (187.5 KB BDP)
     * must experience zero tail-drops, zero ECN marks, and enforce the full 1.5 ms propagation delay */
    mode = SEND_OK;
    uint64_t t0 = 1000000ULL;
    switch_port_q_t bdp_q;
    init_port_q(&bdp_q, 1000.0, 160u, 96u, 1500u, t0);
    rx_wire_len = 1500u;
    rx_udp_dport = ROCEV2_UDP_PORT;
    uint64_t now = t0;
    for (unsigned i = 0; i < 1000u; i++) {
        rx_ready_pkts = 1u;
        assert(rx_into_queue(1, &bdp_q, now));
        assert(tx_from_queue(1, 1, &bdp_q, now));
        if (now < t0 + 1500000ULL)
            assert(bdp_q.tx_pkts == 0u);
        now += 12631ULL; /* 1500 B / 12.631 us = 950.0 Mbps */
    }
    assert(tx_from_queue(1, 1, &bdp_q, now + 1500000ULL));
    assert(bdp_q.tail_drops == 0u && bdp_q.ecn_marks == 0u && bdp_q.peak_q_bytes == 1500u);
    assert(bdp_q.tx_pkts == 1000u && bdp_q.app_roce_pkts == 1000u && bdp_q.cnt == 0u && bdp_q.wire_cnt == 0u);
    free(bdp_q.ring);

    /* oversubscribed 1250 Mbps into the same 1 Gbps / 160 KiB MMU / 96 KiB ECN port must mark ECN and tail-drop */
    switch_port_q_t cong_q;
    init_port_q(&cong_q, 1000.0, 160u, 96u, 1500u, t0);
    now = t0;
    for (unsigned i = 0; i < 1000u; i++) {
        rx_ready_pkts = 1u;
        assert(rx_into_queue(1, &cong_q, now));
        assert(tx_from_queue(1, 1, &cong_q, now));
        now += 9600ULL; /* 1500 B / 9.6 us = 1250.0 Mbps */
    }
    assert(cong_q.ecn_marks > 0u && cong_q.tail_drops > 0u && cong_q.peak_q_bytes <= 160u * 1024u);
    free(cong_q.ring);

    /* WRED (K_min=32KB, K_max=96KB, P_max=10%) marks 0% below K_min, ~5% at midpoint, and 100% at K_max */
    switch_port_q_t wred_q;
    init_port_q_wred(&wred_q, 1000.0, 160u, 32u, 96u, 100000u, 200u, t0);
    wred_q.q_bytes = 31u * 1024u;
    for (unsigned i = 0; i < 2000u; i++)
        assert(!should_mark_wred_ecn(&wred_q));
    wred_q.q_bytes = 64u * 1024u;
    unsigned mid_marks = 0u;
    for (unsigned i = 0; i < 2000u; i++)
        mid_marks += should_mark_wred_ecn(&wred_q) ? 1u : 0u;
    assert(mid_marks >= 60u && mid_marks <= 140u);
    wred_q.q_bytes = 96u * 1024u;
    for (unsigned i = 0; i < 2000u; i++)
        assert(should_mark_wred_ecn(&wred_q));
    free(wred_q.ring);

    /* WRED at P_max=100% must still ramp linearly across [K_min, K_max) (~50% at midpoint) */
    switch_port_q_t wred_full_q;
    init_port_q_wred(&wred_full_q, 1000.0, 160u, 32u, 96u, 1000000u, 200u, t0);
    wred_full_q.q_bytes = 32u * 1024u;
    for (unsigned i = 0; i < 2000u; i++)
        assert(!should_mark_wred_ecn(&wred_full_q));
    wred_full_q.q_bytes = 64u * 1024u;
    unsigned mid_full_marks = 0u;
    for (unsigned i = 0; i < 2000u; i++)
        mid_full_marks += should_mark_wred_ecn(&wred_full_q) ? 1u : 0u;
    assert(mid_full_marks >= 900u && mid_full_marks <= 1100u);
    wred_full_q.q_bytes = 96u * 1024u;
    for (unsigned i = 0; i < 2000u; i++)
        assert(should_mark_wred_ecn(&wred_full_q));
    free(wred_full_q.ring);

    puts("PASS: retryable sends retain frames; fatal/short sends invalidate telemetry; BDP delay & WRED ECN verified");
    return 0;
}
