#ifndef HARQ_H
#define HARQ_H

#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/*
 * codec-agnostic adaptive HARQ + multi-path ECMP spraying primitives:
 *   1. independent-loss proactive parity (P_0 = 0 on lossless links)
 *   2. selective repeat / SACK (RFC 2018) for tiny packet drops
 *   3. type-II HARQ incremental redundancy for burst losses
 *   4. Bresenham / SWRR multi-port spraying with ECN weight deflection
 * header-only, zero-malloc, freestanding C11 (no -lm required).
 */

#define HARQ_IID_FAILURE_TARGET 0.001

typedef enum {
    HARQ_COMPLETE = 0,   /* all K systematic symbols arrived */
    HARQ_DECODE_NOW = 1, /* enough parity symbols on hand to decode */
    HARQ_SACK_RETX = 2,  /* retransmit missing systematic symbols */
    HARQ_IR_PARITY = 3   /* request fresh IR parity symbols */
} harq_action_t;

typedef struct {
    harq_action_t action;
    uint32_t request_count; /* SACK symbol count or IR parity count */
} harq_decision_t;

/*
 * parity budget for >= K + rank_slack arrivals with probability 0.999,
 * capped by max_parity and p <= 0.90; sums negative-binomial mass around
 * the mode to avoid (1 - p)^(K + rank_slack) underflow.
 */
static inline uint32_t harq_iid_parity(uint32_t K, double p, uint32_t rank_slack, uint32_t max_parity)
{
    if (K == 0u || !(p > 0.0) || max_parity == 0u)
        return 0u;
    if (p > 0.90)
        p = 0.90;
    double q = 1.0 - p;
    const double target = HARQ_IID_FAILURE_TARGET * (1.0 - 1e-9); /* guard for tail-sum rounding */

    /* no rank slack needed if originals alone meet failure target */
    if ((double)K * p <= target)
        return 0u;
    double no_loss = 1.0, power = q;
    for (uint32_t n = K; n != 0u; n >>= 1u) {
        if (n & 1u)
            no_loss *= power;
        power *= power;
    }
    if (1.0 - no_loss <= target)
        return 0u;

    const double last = (double)K + rank_slack - 1.0;
    uint64_t mode = (uint64_t)(last * p / q);
    double lower = 1.0, upper = 0.0, term = 1.0;
    for (uint64_t r = mode; r > 0u; r--) {
        double ratio = (double)r / (p * (last + (double)r));
        term *= ratio;
        lower += term;
        if (term <= 1e-13 * (1.0 - ratio))
            break;
    }
    term = 1.0;
    double remainder;
    for (uint64_t r = mode + 1u;; r++) {
        double ratio = p * (last + (double)r) / (double)r;
        term *= ratio;
        upper += term;
        if (term <= 1e-13 * (1.0 - ratio)) {
            remainder = term * ratio / (1.0 - ratio);
            break;
        }
    }

    const double threshold = target * (lower + upper);
    double tail = upper + remainder;
    uint64_t losses = mode;
    term = 1.0;
    if (tail > threshold) {
        while (tail > threshold && losses + rank_slack < max_parity) {
            losses++;
            term *= p * (last + (double)losses) / (double)losses;
            tail -= term;
        }
    } else {
        while (losses > 0u && tail + term <= threshold) {
            tail += term;
            term *= (double)losses / (p * (last + (double)losses));
            losses--;
        }
    }
    uint64_t repairs = losses + rank_slack;
    return repairs < max_parity ? (uint32_t)repairs : max_parity;
}

/* update EWMA packet loss estimate; snaps to 0.0 below 2e-6 on clean links */
static inline double harq_ewma_update(double prev_ewma, uint32_t tx_pkts, uint32_t lost_pkts, double alpha)
{
    bool prev_valid = (prev_ewma > 0.0 && prev_ewma <= 1.0);
    if (tx_pkts == 0u)
        return prev_valid ? prev_ewma : 0.0;
    if (!(alpha > 0.0 && alpha <= 1.0))
        alpha = 0.125;
    double sample = (lost_pkts >= tx_pkts) ? 1.0 : ((double)lost_pkts / (double)tx_pkts);
    double next = !prev_valid ? sample : ((1.0 - alpha) * prev_ewma + alpha * sample);
    if (lost_pkts == 0u && next < 2e-6)
        return 0.0;
    return next;
}

/* select immediate completion, FEC decode, SACK retransmit, or HARQ-IR */
static inline harq_decision_t harq_plan_feedback(uint32_t missing_sys, uint32_t rx_repairs, uint32_t sack_thresh, uint32_t ir_slack)
{
    harq_decision_t d = {HARQ_COMPLETE, 0u};
    if (missing_sys == 0u)
        return d;

    uint32_t target_repairs = (UINT32_MAX - missing_sys < ir_slack) ? UINT32_MAX : (missing_sys + ir_slack);
    if (rx_repairs >= target_repairs) {
        d.action = HARQ_DECODE_NOW;
        return d;
    }

    uint32_t ir_deficit = target_repairs - rx_repairs;
    if (missing_sys <= sack_thresh && (rx_repairs == 0u || missing_sys < ir_deficit)) {
        d.action = HARQ_SACK_RETX;
        d.request_count = missing_sys;
        return d;
    }

    d.action = HARQ_IR_PARITY;
    d.request_count = ir_deficit;
    return d;
}

/* Bresenham / SWRR multi-port ECMP selector */
static inline uint32_t swrr_next(int32_t *cur, const int32_t *weights, uint32_t n)
{
    if (n <= 1u || !cur)
        return 0u;
    if (!weights) {
        uint32_t idx = (uint32_t)(*cur) % n;
        *cur = (int32_t)((idx + 1u) % n);
        return idx;
    }

    int32_t total = 0;
    uint32_t best = 0u;
    int32_t best_val = INT32_MIN;
    for (uint32_t i = 0; i < n; i++) {
        int32_t w = (weights[i] > 0) ? weights[i] : 1;
        cur[i] += w;
        total += w;
        if (cur[i] > best_val) {
            best_val = cur[i];
            best = i;
        }
    }
    cur[best] -= total;
    return best;
}

/*
 * precomputed O(1) smooth WRR schedule ring (bresenham limit-cycle + water-filling
 * chiu-jain AIMD weight conservation + per-connection fisher-yates port permutation):
 *   - materializes one M-packet smooth WRR period (M = 16 * n <= 512) lazily across updates
 *   - O(1) steady-state selection: ring[cursor] with branchless wrap (no per-packet port scan)
 *   - conserves total cycle budget M * 256 in Q8 fixed-point across healthy ports
 */
#define SWRR_RING_MAX_PORTS 32u
#define SWRR_RING_MAX_LEN 512u
#define SWRR_RING_Q_UNIT 256u

typedef struct {
    uint32_t n;
    uint32_t m;
    uint32_t cursor;
    uint32_t build_rem;
    uint32_t blackhole_mask;
    uint16_t origin_cursor;
    bool nonuniform;
    uint8_t perm[SWRR_RING_MAX_PORTS];
    uint32_t q_w[SWRR_RING_MAX_PORTS];
    uint16_t w[SWRR_RING_MAX_PORTS];
    int16_t pw[SWRR_RING_MAX_PORTS];
    int16_t cur[SWRR_RING_MAX_PORTS];
    int16_t origin_cur[SWRR_RING_MAX_PORTS];
    uint8_t ring[SWRR_RING_MAX_LEN];
} swrr_ring_t;

static inline uint32_t swrr_ring_sanitize_blackhole(uint32_t n, uint32_t bh_mask)
{
    if (n <= 1u || bh_mask == 0u)
        return 0u;
    uint32_t valid_bits = (n >= 32u) ? ~0u : ((1u << n) - 1u);
    uint32_t bh = bh_mask & valid_bits;
    if ((uint32_t)__builtin_popcount(bh) >= n)
        return 0u;
    return bh;
}

static inline uint32_t swrr_step4(int16_t cur[4], const int16_t pw[4], int16_t total)
{
    for (uint32_t i = 0u; i < 4u; i++)
        cur[i] = (int16_t)(cur[i] + pw[i]);
    uint32_t best = 0u;
    int16_t best_val = cur[0];
    for (uint32_t i = 1u; i < 4u; i++) {
        if (cur[i] > best_val) {
            best_val = cur[i];
            best = i;
        }
    }
    cur[best] = (int16_t)(cur[best] - total);
    return best;
}

static inline uint32_t swrr_step8(int16_t cur[8], const int16_t pw[8], int16_t total)
{
    for (uint32_t i = 0u; i < 8u; i++)
        cur[i] = (int16_t)(cur[i] + pw[i]);
    uint32_t best = 0u;
    int16_t best_val = cur[0];
    for (uint32_t i = 1u; i < 8u; i++) {
        if (cur[i] > best_val) {
            best_val = cur[i];
            best = i;
        }
    }
    cur[best] = (int16_t)(cur[best] - total);
    return best;
}

static inline uint32_t swrr_step16(int16_t cur[16], const int16_t pw[16], int16_t total)
{
    for (uint32_t i = 0u; i < 16u; i++)
        cur[i] = (int16_t)(cur[i] + pw[i]);
    uint32_t best = 0u;
    int16_t best_val = cur[0];
    for (uint32_t i = 1u; i < 16u; i++) {
        if (cur[i] > best_val) {
            best_val = cur[i];
            best = i;
        }
    }
    cur[best] = (int16_t)(cur[best] - total);
    return best;
}

static inline uint32_t swrr_step32(int16_t cur[32], const int16_t pw[32], int16_t total)
{
    for (uint32_t i = 0u; i < 32u; i++)
        cur[i] = (int16_t)(cur[i] + pw[i]);
    uint32_t best = 0u;
    int16_t best_val = cur[0];
    for (uint32_t i = 1u; i < 32u; i++) {
        if (cur[i] > best_val) {
            best_val = cur[i];
            best = i;
        }
    }
    cur[best] = (int16_t)(cur[best] - total);
    return best;
}

static inline uint32_t swrr_ring_step_once(swrr_ring_t *r)
{
    const int16_t tot = (int16_t)r->m;
    if (r->n <= 4u)
        return swrr_step4(r->cur, r->pw, tot);
    if (r->n <= 8u)
        return swrr_step8(r->cur, r->pw, tot);
    if (r->n <= 16u)
        return swrr_step16(r->cur, r->pw, tot);
    return swrr_step32(r->cur, r->pw, tot);
}

/* advance saved limit-cycle credit vector to current cursor before applying new weights */
static inline void swrr_ring_sync_cur_to_cursor(swrr_ring_t *r)
{
    if (r->build_rem > 0u || r->n <= 1u)
        return;
    const uint32_t n = r->n;
    const uint32_t m = r->m;
    const uint32_t cur_pos = (r->cursor < m) ? r->cursor : 0u;
    const uint32_t orig_pos = (r->origin_cursor < m) ? r->origin_cursor : 0u;
    const uint32_t delta = (cur_pos >= orig_pos) ? (cur_pos - orig_pos) : (cur_pos + m - orig_pos);
    uint16_t hits[SWRR_RING_MAX_PORTS] = {0};
    uint32_t idx = orig_pos;
    for (uint32_t s = 0u; s < delta; s++) {
        hits[r->ring[idx]]++;
        idx = (idx + 1u < m) ? (idx + 1u) : 0u;
    }
    for (uint32_t k = 0u; k < n; k++) {
        if (r->pw[k] <= 0) {
            r->cur[k] = -16384;
            continue;
        }
        int32_t c = (int32_t)r->origin_cur[k] + (int32_t)delta * (int32_t)r->pw[k] - (int32_t)m * (int32_t)hits[r->perm[k]];
        r->cur[k] = (int16_t)c;
    }
    for (uint32_t k = n; k < SWRR_RING_MAX_PORTS; k++)
        r->cur[k] = -16384;
}

static inline void swrr_ring_apply_w(swrr_ring_t *r, bool eager_reset)
{
    const uint32_t n = r->n;
    const uint32_t m = r->m;
    if (n <= 1u) {
        r->pw[0] = 1;
        r->cur[0] = 0;
        r->origin_cur[0] = 0;
        r->origin_cursor = 0u;
        r->build_rem = 0u;
        r->ring[0] = 0u;
        return;
    }

    if (eager_reset) {
        for (uint32_t k = 0u; k < SWRR_RING_MAX_PORTS; k++) {
            if (k < n && r->w[r->perm[k]] > 0u) {
                r->pw[k] = (int16_t)r->w[r->perm[k]];
                r->cur[k] = 0;
                r->origin_cur[k] = 0;
            } else {
                r->pw[k] = 0;
                r->cur[k] = -16384;
                r->origin_cur[k] = -16384;
            }
        }
        if (!r->nonuniform && (m % n) == 0u) {
            for (uint32_t t = 0u; t < m; t++)
                r->ring[t] = r->perm[t % n];
        } else {
            for (uint32_t t = 0u; t < m; t++)
                r->ring[t] = r->perm[swrr_ring_step_once(r)];
        }
        r->origin_cursor = 0u;
        r->build_rem = 0u;
        return;
    }

    swrr_ring_sync_cur_to_cursor(r);
    for (uint32_t k = 0u; k < SWRR_RING_MAX_PORTS; k++) {
        if (k < n && r->w[r->perm[k]] > 0u) {
            int16_t c = (r->cur[k] <= -16384) ? 0 : r->cur[k];
            r->pw[k] = (int16_t)r->w[r->perm[k]];
            r->cur[k] = c;
            r->origin_cur[k] = c;
        } else {
            r->pw[k] = 0;
            r->cur[k] = -16384;
            r->origin_cur[k] = -16384;
        }
    }
    r->origin_cursor = (uint16_t)((r->cursor < m) ? r->cursor : 0u);
    r->build_rem = m;
}

static inline void swrr_ring_quantize_weights(swrr_ring_t *r, const uint16_t *src_w)
{
    const uint32_t n = r->n;
    const uint32_t m = r->m;
    uint64_t total_raw = 0ULL;
    for (uint32_t i = 0u; i < n; i++)
        total_raw += (src_w[i] > 0u) ? src_w[i] : 1u;

    uint32_t assigned = 0u;
    uint64_t rem[SWRR_RING_MAX_PORTS];
    for (uint32_t i = 0u; i < n; i++) {
        uint64_t rw = (src_w[i] > 0u) ? src_w[i] : 1u;
        uint64_t num = (uint64_t)m * rw;
        uint32_t q = (uint32_t)(num / total_raw);
        rem[i] = num % total_raw;
        if (q == 0u) {
            q = 1u;
            rem[i] = 0ULL;
        }
        r->w[i] = (uint16_t)q;
        assigned += q;
    }

    while (assigned < m) {
        uint32_t best = r->perm[0];
        uint64_t best_rem = 0ULL;
        bool found = false;
        for (uint32_t k = 0u; k < n; k++) {
            uint32_t p = r->perm[k];
            if (!found || rem[p] > best_rem) {
                best = p;
                best_rem = rem[p];
                found = true;
            }
        }
        r->w[best]++;
        rem[best] = 0ULL;
        assigned++;
    }

    while (assigned > m) {
        uint32_t best = r->perm[0];
        uint16_t best_w = 0u;
        for (uint32_t k = 0u; k < n; k++) {
            uint32_t p = r->perm[k];
            if (r->w[p] > 1u && r->w[p] > best_w) {
                best = p;
                best_w = r->w[p];
            }
        }
        if (best_w <= 1u)
            break;
        r->w[best]--;
        assigned--;
    }

    bool nonunif = false;
    uint32_t base = m / n;
    uint32_t u_rem = m % n;
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t p = r->perm[k];
        uint16_t exp_w = (uint16_t)(base + ((k < u_rem) ? 1u : 0u));
        if (r->w[p] != exp_w)
            nonunif = true;
        r->q_w[p] = (uint32_t)r->w[p] * SWRR_RING_Q_UNIT;
    }
    r->nonuniform = nonunif;
    swrr_ring_apply_w(r, true);
}

static inline void swrr_ring_sync_from_q(swrr_ring_t *r, bool force_build)
{
    const uint32_t n = r->n;
    const uint32_t m = r->m;
    const uint32_t bh = swrr_ring_sanitize_blackhole(n, r->blackhole_mask);
    uint16_t next_w[SWRR_RING_MAX_PORTS];
    uint32_t rem[SWRR_RING_MAX_PORTS];
    uint32_t assigned = 0u;

    for (uint32_t i = 0u; i < n; i++) {
        if (((bh >> i) & 1u) != 0u) {
            r->q_w[i] = 0u;
            next_w[i] = 0u;
            rem[i] = 0u;
            continue;
        }
        uint32_t q = r->q_w[i] / SWRR_RING_Q_UNIT;
        uint32_t f = r->q_w[i] % SWRR_RING_Q_UNIT;
        if (q == 0u) {
            q = 1u;
            f = 0u;
        }
        next_w[i] = (uint16_t)q;
        rem[i] = f;
        assigned += q;
    }

    while (assigned < m) {
        uint32_t best = r->perm[0];
        uint32_t best_rem = 0u;
        bool found = false;
        for (uint32_t k = 0u; k < n; k++) {
            uint32_t p = r->perm[k];
            if (((bh >> p) & 1u) != 0u)
                continue;
            if (!found || rem[p] > best_rem) {
                best = p;
                best_rem = rem[p];
                found = true;
            }
        }
        if (!found)
            break;
        next_w[best]++;
        rem[best] = 0u;
        assigned++;
    }

    while (assigned > m) {
        uint32_t best = r->perm[0];
        uint16_t best_w = 0u;
        for (uint32_t k = 0u; k < n; k++) {
            uint32_t p = r->perm[k];
            if (((bh >> p) & 1u) == 0u && next_w[p] > 1u && next_w[p] > best_w) {
                best = p;
                best_w = next_w[p];
            }
        }
        if (best_w <= 1u)
            break;
        next_w[best]--;
        assigned--;
    }

    bool nonunif = (bh != 0u);
    bool w_changed = force_build;
    uint32_t tot_q = m * SWRR_RING_Q_UNIT;
    uint32_t base_q = tot_q / n;
    uint32_t rem_q = tot_q % n;
    uint32_t base_w = m / n;
    uint32_t rem_w = m % n;
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t p = r->perm[k];
        uint16_t exp_w = (uint16_t)(base_w + ((k < rem_w) ? 1u : 0u));
        uint32_t exp_q = base_q + ((k < rem_q) ? 1u : 0u);
        if (next_w[p] != exp_w || r->q_w[p] != exp_q)
            nonunif = true;
        if (next_w[p] != r->w[p]) {
            r->w[p] = next_w[p];
            w_changed = true;
        }
    }
    r->nonuniform = nonunif;
    if (w_changed)
        swrr_ring_apply_w(r, force_build);
}

static inline void swrr_ring_renorm_q(swrr_ring_t *r, uint32_t prefer_skip_mask, uint32_t hard_hot_mask, uint32_t pinned_mask,
                                      uint32_t unprobed_pinned_mask)
{
    const uint32_t n = r->n;
    const uint32_t bh = swrr_ring_sanitize_blackhole(n, r->blackhole_mask);
    const uint32_t tot = r->m * SWRR_RING_Q_UNIT;
    const uint32_t unif_q = tot / n;
    const uint32_t cap_q = (n <= 4u) ? (tot - SWRR_RING_Q_UNIT) : (4u * unif_q);

    uint32_t target_q[SWRR_RING_MAX_PORTS];
    uint32_t base_q = tot / n;
    uint32_t rem_q = tot % n;
    for (uint32_t k = 0u; k < n; k++)
        target_q[r->perm[k]] = base_q + ((k < rem_q) ? 1u : 0u);

    uint64_t cur_sum = 0ULL;
    for (uint32_t i = 0u; i < n; i++) {
        if (((bh >> i) & 1u) != 0u) {
            r->q_w[i] = 0u;
            continue;
        }
        if (r->q_w[i] < SWRR_RING_Q_UNIT)
            r->q_w[i] = SWRR_RING_Q_UNIT;
        if (r->q_w[i] > cap_q)
            r->q_w[i] = cap_q;
        cur_sum += r->q_w[i];
    }

    /* water-fill healthy paths up to cap_q, then relax cap_q on healthy paths before
     * spilling to congested or loss-pinned tiers; blackholed paths stay strictly at zero */
    const uint32_t pass_masks[8] = {prefer_skip_mask, prefer_skip_mask, hard_hot_mask,        hard_hot_mask,
                                    pinned_mask,      pinned_mask,      unprobed_pinned_mask, 0u};
    const uint32_t pass_caps[8] = {cap_q, tot, cap_q, tot, cap_q, tot, tot, tot};
    for (int pass = 0; pass < 8 && cur_sum < tot; pass++) {
        uint32_t mask = pass_masks[pass] | bh;
        uint32_t pass_cap = pass_caps[pass];
        while (cur_sum < tot) {
            uint32_t cnt = 0u;
            for (uint32_t i = 0u; i < n; i++) {
                if (((mask >> i) & 1u) == 0u && r->q_w[i] < pass_cap)
                    cnt++;
            }
            if (cnt == 0u)
                break;
            uint64_t rem_need = (uint64_t)tot - cur_sum;
            uint32_t add_each = (uint32_t)(rem_need / cnt);
            uint32_t add_rem = (uint32_t)(rem_need % cnt);
            for (uint32_t k = 0u; k < n && cur_sum < tot; k++) {
                uint32_t i = r->perm[k];
                if (((mask >> i) & 1u) != 0u || r->q_w[i] >= pass_cap)
                    continue;
                uint32_t inc = add_each + ((add_rem > 0u) ? 1u : 0u);
                if (add_rem > 0u)
                    add_rem--;
                uint32_t room = pass_cap - r->q_w[i];
                if (inc > room)
                    inc = room;
                r->q_w[i] += inc;
                cur_sum += inc;
            }
        }
    }

    /* proportional shave from above-uniform surplus during clean ACK recovery */
    for (int pass = 0; pass < 2 && cur_sum > tot; pass++) {
        uint64_t free_surplus = 0ULL;
        for (uint32_t k = 0u; k < n; k++) {
            uint32_t i = r->perm[k];
            if (((bh >> i) & 1u) != 0u)
                continue;
            uint32_t floor_q = (pass == 0) ? target_q[i] : SWRR_RING_Q_UNIT;
            if (((pass == 0 && ((prefer_skip_mask >> i) & 1u) != 0u)) || r->q_w[i] <= floor_q)
                continue;
            free_surplus += (r->q_w[i] - floor_q);
        }
        if (free_surplus == 0ULL)
            continue;
        uint64_t excess = cur_sum - tot;
        if (excess >= free_surplus) {
            for (uint32_t k = 0u; k < n; k++) {
                uint32_t i = r->perm[k];
                if (((bh >> i) & 1u) != 0u)
                    continue;
                uint32_t floor_q = (pass == 0) ? target_q[i] : SWRR_RING_Q_UNIT;
                if (((pass == 0 && ((prefer_skip_mask >> i) & 1u) != 0u)) || r->q_w[i] <= floor_q)
                    continue;
                cur_sum -= (r->q_w[i] - floor_q);
                r->q_w[i] = floor_q;
            }
        } else {
            for (uint32_t k = 0u; k < n && cur_sum > tot; k++) {
                uint32_t i = r->perm[k];
                if (((bh >> i) & 1u) != 0u)
                    continue;
                uint32_t floor_q = (pass == 0) ? target_q[i] : SWRR_RING_Q_UNIT;
                if (((pass == 0 && ((prefer_skip_mask >> i) & 1u) != 0u)) || r->q_w[i] <= floor_q)
                    continue;
                uint64_t avail = r->q_w[i] - floor_q;
                uint64_t cut = (avail * excess + free_surplus - 1ULL) / free_surplus;
                if (cut > avail)
                    cut = avail;
                if (cut > cur_sum - tot)
                    cut = cur_sum - tot;
                r->q_w[i] -= (uint32_t)cut;
                cur_sum -= cut;
            }
        }
    }
}

static inline void swrr_ring_init(swrr_ring_t *r, uint32_t n, uint64_t seed)
{
    if (!r)
        return;
    if (n == 0u)
        n = 1u;
    if (n > SWRR_RING_MAX_PORTS)
        n = SWRR_RING_MAX_PORTS;
    r->n = n;
    r->blackhole_mask = 0u;
    for (uint32_t i = 0u; i < SWRR_RING_MAX_PORTS; i++) {
        r->perm[i] = (uint8_t)i;
        r->q_w[i] = 0u;
        r->w[i] = 0u;
        r->pw[i] = 0;
        r->cur[i] = -16384;
        r->origin_cur[i] = -16384;
    }
    if (n == 1u) {
        r->m = 1u;
        r->cursor = 0u;
        r->build_rem = 0u;
        r->origin_cursor = 0u;
        r->nonuniform = false;
        r->q_w[0] = SWRR_RING_Q_UNIT;
        r->w[0] = 1u;
        r->pw[0] = 1;
        r->cur[0] = 0;
        r->origin_cur[0] = 0;
        r->ring[0] = 0u;
        return;
    }

    r->m = 16u * n;
    r->build_rem = 0u;
    r->origin_cursor = 0u;

    if (seed == 0ULL) {
        r->cursor = 0u;
    } else {
        uint64_t z = seed + 0x9E3779B97F4A7C15ULL;
        for (uint32_t i = n - 1u; i > 0u; i--) {
            z += 0x9E3779B97F4A7C15ULL;
            uint64_t x = z;
            x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
            x ^= (x >> 31u);
            uint32_t j = (uint32_t)(x % (uint64_t)(i + 1u));
            uint8_t tmp = r->perm[i];
            r->perm[i] = r->perm[j];
            r->perm[j] = tmp;
        }
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        r->cursor = (uint32_t)((z >> 32u) % (uint64_t)r->m);
    }

    uint32_t tot_q = r->m * SWRR_RING_Q_UNIT;
    uint32_t base_q = tot_q / n;
    uint32_t rem_q = tot_q % n;
    for (uint32_t k = 0u; k < n; k++)
        r->q_w[r->perm[k]] = base_q + ((k < rem_q) ? 1u : 0u);
    swrr_ring_sync_from_q(r, true);
}

static inline void swrr_ring_set_weights(swrr_ring_t *r, const int32_t *weights, uint32_t n)
{
    if (!r)
        return;
    if (r->n != n || r->m == 0u)
        swrr_ring_init(r, n, 0ULL);
    r->blackhole_mask = 0u;
    if (r->n <= 1u || !weights) {
        uint32_t tot_q = r->m * SWRR_RING_Q_UNIT;
        uint32_t base_q = tot_q / r->n;
        uint32_t rem_q = tot_q % r->n;
        for (uint32_t k = 0u; k < r->n; k++)
            r->q_w[r->perm[k]] = base_q + ((k < rem_q) ? 1u : 0u);
        swrr_ring_sync_from_q(r, true);
        return;
    }
    uint16_t tmp[SWRR_RING_MAX_PORTS];
    for (uint32_t i = 0u; i < r->n; i++) {
        int32_t w = weights[i];
        tmp[i] = (w <= 1) ? 1u : ((w > 4096) ? 4096u : (uint16_t)w);
    }
    swrr_ring_quantize_weights(r, tmp);
}

static inline uint32_t swrr_ring_next(swrr_ring_t *r)
{
    if (!r || r->n <= 1u)
        return 0u;
    const uint32_t m = r->m;
    const uint32_t idx = (r->cursor < m) ? r->cursor : 0u;
    r->cursor = (idx + 1u < m) ? (idx + 1u) : 0u;
    if (r->build_rem == 0u)
        return r->ring[idx];

    uint8_t p = r->perm[swrr_ring_step_once(r)];
    r->ring[idx] = p;
    r->build_rem--;
    if (r->build_rem == 0u) {
        bool closed = true;
        for (uint32_t k = 0u; k < r->n; k++) {
            if (r->cur[k] != r->origin_cur[k]) {
                closed = false;
                break;
            }
        }
        if (!closed) {
            for (uint32_t k = 0u; k < r->n; k++)
                r->origin_cur[k] = r->cur[k];
            r->origin_cursor = (uint16_t)r->cursor;
            r->build_rem = m;
        }
    }
    return p;
}

static inline bool swrr_ring_update_delay(swrr_ring_t *r, uint32_t ecn_hot_mask, uint32_t delay_hot_mask, uint32_t loss_hot_mask,
                                          uint32_t *loss_pinned_mask, uint32_t probed_mask, uint32_t blackhole_mask,
                                          bool is_clean_ack)
{
    if (!r || r->n <= 1u)
        return false;

    const uint32_t n = r->n;
    const uint32_t valid_bits = (n >= 32u) ? ~0u : ((1u << n) - 1u);
    uint32_t tot_q = r->m * SWRR_RING_Q_UNIT;
    uint32_t base_q = tot_q / n;
    uint32_t rem_q = tot_q % n;
    uint32_t target_q[SWRR_RING_MAX_PORTS];
    for (uint32_t k = 0u; k < n; k++)
        target_q[r->perm[k]] = base_q + ((k < rem_q) ? 1u : 0u);
    const uint32_t step_q = (base_q >= 16u) ? (base_q / 16u) : 1u;

    uint32_t prev_bh = swrr_ring_sanitize_blackhole(n, r->blackhole_mask);
    uint32_t next_bh = swrr_ring_sanitize_blackhole(n, blackhole_mask & ~probed_mask);
    bool bh_changed = (next_bh != prev_bh);
    r->blackhole_mask = next_bh;

    uint32_t prev_pinned = prev_bh | next_bh;
    if (loss_pinned_mask) {
        uint32_t raw_pin = *loss_pinned_mask & valid_bits;
        for (uint32_t i = 0u; i < n; i++) {
            if (((raw_pin >> i) & 1u) != 0u && r->q_w[i] < target_q[i])
                prev_pinned |= (1u << i);
        }
    }
    uint32_t revived_bh = prev_bh & ~next_bh;
    if (revived_bh != 0u) {
        for (uint32_t i = 0u; i < n; i++) {
            if (((revived_bh >> i) & 1u) != 0u && r->q_w[i] < SWRR_RING_Q_UNIT)
                r->q_w[i] = SWRR_RING_Q_UNIT;
        }
    }
    if (next_bh != 0u) {
        for (uint32_t i = 0u; i < n; i++) {
            if (((next_bh >> i) & 1u) != 0u)
                r->q_w[i] = 0u;
        }
    }
    uint32_t pinned = prev_pinned;
    /* healed blackhole ports revive directly to the w=1 probe floor on their recovery packet */
    uint32_t eff_probed = probed_mask & ~revived_bh;
    uint32_t halve_mask = ((ecn_hot_mask | delay_hot_mask) & valid_bits) & ~next_bh;
    uint32_t hot_mask = (halve_mask | (loss_hot_mask & valid_bits)) & ~next_bh;

    if (hot_mask != 0u || bh_changed) {
        /* delay-skewed paths halve weight smoothly like ECN, and require a clean probe to step back up */
        pinned |= (((loss_hot_mask | delay_hot_mask) & valid_bits) | next_bh);
        bool changed = bh_changed;
        for (uint32_t i = 0u; i < n; i++) {
            if (((next_bh >> i) & 1u) != 0u)
                continue;
            uint32_t prev = r->q_w[i];
            if (((loss_hot_mask >> i) & 1u) != 0u) {
                r->q_w[i] = SWRR_RING_Q_UNIT;
            } else if (((halve_mask >> i) & 1u) != 0u) {
                uint32_t half = prev >> 1u;
                r->q_w[i] = (half >= SWRR_RING_Q_UNIT) ? half : SWRR_RING_Q_UNIT;
            }
            if (r->q_w[i] != prev)
                changed = true;
        }
        uint32_t clean_probed = ((eff_probed & ~hot_mask) & prev_pinned) & ~next_bh;
        if (clean_probed != 0u) {
            for (uint32_t i = 0u; i < n; i++) {
                if (((clean_probed >> i) & 1u) != 0u && r->q_w[i] < target_q[i]) {
                    uint32_t next_q = r->q_w[i] + step_q;
                    r->q_w[i] = (next_q < target_q[i]) ? next_q : target_q[i];
                    if (r->q_w[i] >= target_q[i])
                        pinned &= ~(1u << i);
                    changed = true;
                }
            }
        }
        if (changed) {
            uint32_t unprobed_pinned = (pinned & ~clean_probed) | next_bh;
            swrr_ring_renorm_q(r, hot_mask | pinned, hot_mask | unprobed_pinned, pinned, unprobed_pinned);
            swrr_ring_sync_from_q(r, false);
        }
        for (uint32_t i = 0u; i < n; i++) {
            if (((next_bh >> i) & 1u) == 0u && r->q_w[i] >= target_q[i])
                pinned &= ~(1u << i);
        }
        if (loss_pinned_mask)
            *loss_pinned_mask = pinned;
        return r->nonuniform;
    }

    if (!r->nonuniform) {
        if (loss_pinned_mask)
            *loss_pinned_mask = 0u;
        return false;
    }
    if (!is_clean_ack && (eff_probed & pinned & ~next_bh) == 0u) {
        if (loss_pinned_mask)
            *loss_pinned_mask = pinned;
        return r->nonuniform;
    }

    uint32_t locked_mask = next_bh;
    bool changed = false;
    for (uint32_t i = 0u; i < n; i++) {
        if (((next_bh >> i) & 1u) != 0u)
            continue;
        bool is_pinned = (((pinned >> i) & 1u) != 0u);
        bool is_probed = (((eff_probed >> i) & 1u) != 0u);
        bool can_step = is_pinned ? is_probed : is_clean_ack;
        if (!can_step && r->q_w[i] < target_q[i]) {
            locked_mask |= (1u << i);
        } else if (can_step && r->q_w[i] < target_q[i]) {
            uint32_t next_q = r->q_w[i] + step_q;
            r->q_w[i] = (next_q < target_q[i]) ? next_q : target_q[i];
            if (r->q_w[i] >= target_q[i])
                pinned &= ~(1u << i);
            changed = true;
        }
    }
    if (changed) {
        uint32_t below_mask = locked_mask;
        for (uint32_t i = 0u; i < n; i++) {
            if (r->q_w[i] <= target_q[i])
                below_mask |= (1u << i);
        }
        uint32_t unprobed_pinned = (pinned & locked_mask) | next_bh;
        swrr_ring_renorm_q(r, below_mask, pinned | locked_mask, pinned, unprobed_pinned);
        swrr_ring_sync_from_q(r, false);
    }
    for (uint32_t i = 0u; i < n; i++) {
        if (((next_bh >> i) & 1u) == 0u && r->q_w[i] >= target_q[i])
            pinned &= ~(1u << i);
    }
    if (loss_pinned_mask)
        *loss_pinned_mask = pinned;
    return r->nonuniform;
}

static inline bool swrr_ring_update_ex(swrr_ring_t *r, uint32_t ecn_hot_mask, uint32_t loss_hot_mask, uint32_t *loss_pinned_mask,
                                       uint32_t probed_mask, uint32_t blackhole_mask, bool is_clean_ack)
{
    return swrr_ring_update_delay(r, ecn_hot_mask, 0u, loss_hot_mask, loss_pinned_mask, probed_mask, blackhole_mask, is_clean_ack);
}

static inline bool swrr_ring_update(swrr_ring_t *r, uint32_t ecn_hot_mask, uint32_t loss_hot_mask, uint32_t *loss_pinned_mask,
                                    uint32_t probed_mask, bool is_clean_ack)
{
    uint32_t bh = r ? r->blackhole_mask : 0u;
    return swrr_ring_update_ex(r, ecn_hot_mask, loss_hot_mask, loss_pinned_mask, probed_mask, bh, is_clean_ack);
}

/*
 * congestion-window + token-bucket pacer with ECN / queue-delay control:
 *   - non-congestive drops keep cwnd and pacing rate untouched
 *   - ECN or sustained queue delay paces cwnd/rate
 *   - proactive parity clamping is gated strictly on verified ECN (cong_level)
 */
#define HARQ_MIN_RTT_WINDOW_NS 2000000000ULL

typedef struct {
    uint64_t cwnd_bytes;
    uint64_t min_cwnd_bytes;
    uint64_t max_cwnd_bytes;
    uint64_t rate_Bps;
    uint64_t min_rate_Bps;
    uint64_t max_rate_Bps;
    uint64_t target_rate_Bps;
    uint64_t target_cwnd_bytes;
    uint64_t max_burst_bytes;
    double tokens_bytes;
    uint64_t last_refill_ns;
    uint64_t last_cut_ns;
    uint64_t last_rec_ns;
    uint64_t rec_acked_bytes;
    uint64_t min_rtt_ns;
    uint64_t min_rtt_stamp_ns;
    uint64_t srtt_ns;
    uint64_t target_qdelay_ns;
    uint64_t prev_qdelay_ns;
    uint64_t prev_qdelay_stamp_ns;
    double qdelay_vel;
    double ecn_alpha;
    double cong_level;
    double delay_cong_level;
    double cut_sev;
    uint32_t fast_rec_steps;
    bool has_prev_qdelay;
    bool has_prior_cut;
    bool auto_target_qdelay;
} harq_pacer_t;

static inline void harq_pacer_init(harq_pacer_t *p, uint64_t init_cwnd, uint64_t min_cwnd, uint64_t max_cwnd, uint64_t min_rate_Bps,
                                   uint64_t max_rate_Bps, uint64_t target_qdelay_ns, uint64_t now_ns)
{
    if (!p)
        return;
    if (min_cwnd < 4096u)
        min_cwnd = 4096u;
    if (max_cwnd < min_cwnd)
        max_cwnd = min_cwnd;
    if (init_cwnd < min_cwnd)
        init_cwnd = min_cwnd;
    if (init_cwnd > max_cwnd)
        init_cwnd = max_cwnd;
    if (min_rate_Bps == 0u)
        min_rate_Bps = 1000000ULL;
    if (max_rate_Bps == 0u)
        max_rate_Bps = min_rate_Bps;
    else if (min_rate_Bps > max_rate_Bps)
        min_rate_Bps = max_rate_Bps;

    p->cwnd_bytes = init_cwnd;
    p->min_cwnd_bytes = min_cwnd;
    p->max_cwnd_bytes = max_cwnd;
    p->rate_Bps = max_rate_Bps;
    p->min_rate_Bps = min_rate_Bps;
    p->max_rate_Bps = max_rate_Bps;
    p->target_rate_Bps = max_rate_Bps;
    p->target_cwnd_bytes = init_cwnd;
    p->max_burst_bytes = 1024ULL * 1024ULL;
    uint64_t init_tok = (init_cwnd < p->max_burst_bytes) ? init_cwnd : p->max_burst_bytes;
    p->tokens_bytes = (double)init_tok;
    p->last_refill_ns = now_ns;
    p->last_cut_ns = 0u;
    p->last_rec_ns = now_ns;
    p->rec_acked_bytes = 0u;
    p->min_rtt_ns = 0u;
    p->min_rtt_stamp_ns = now_ns;
    p->srtt_ns = 0u;
    p->target_qdelay_ns = target_qdelay_ns;
    p->prev_qdelay_ns = 0u;
    p->prev_qdelay_stamp_ns = 0u;
    p->qdelay_vel = 0.0;
    p->ecn_alpha = 0.0;
    p->cong_level = 0.0;
    p->delay_cong_level = 0.0;
    p->cut_sev = 0.0;
    p->fast_rec_steps = 0u;
    p->has_prev_qdelay = false;
    p->has_prior_cut = false;
    p->auto_target_qdelay = false;
}

static inline double harq_pacer_effective_cong(const harq_pacer_t *p)
{
    if (!p)
        return 0.0;
    return (p->cong_level > p->delay_cong_level) ? p->cong_level : p->delay_cong_level;
}

static inline uint64_t harq_pacer_budget(harq_pacer_t *p, uint64_t inflight_bytes, uint64_t now_ns)
{
    if (!p)
        return 0u;
    if (now_ns > p->last_refill_ns) {
        uint64_t dt_ns = now_ns - p->last_refill_ns;
        p->last_refill_ns = now_ns;
        p->tokens_bytes += (double)p->rate_Bps * (double)dt_ns * 1e-9;
    }
    uint64_t burst_cap = (p->cwnd_bytes < p->max_burst_bytes) ? p->cwnd_bytes : p->max_burst_bytes;
    if (burst_cap < p->min_cwnd_bytes)
        burst_cap = p->min_cwnd_bytes;
    if (p->tokens_bytes > (double)burst_cap)
        p->tokens_bytes = (double)burst_cap;

    uint64_t tok = (p->tokens_bytes > 0.0) ? (uint64_t)p->tokens_bytes : 0u;
    if (inflight_bytes >= p->cwnd_bytes)
        return 0u;
    uint64_t win_avail = p->cwnd_bytes - inflight_bytes;
    return (win_avail < tok) ? win_avail : tok;
}

static inline void harq_pacer_consume(harq_pacer_t *p, uint64_t sent_bytes)
{
    if (!p)
        return;
    double sb = (double)sent_bytes;
    p->tokens_bytes = (sb >= p->tokens_bytes) ? 0.0 : (p->tokens_bytes - sb);
}

/* DCQCN-style ECN/delay reaction point with cross-port correlation and non-ECN incast parity clamping */
static inline bool harq_pacer_on_ack_core(harq_pacer_t *p, uint64_t acked_bytes, uint64_t rtt_ns, uint32_t rx_pkts,
                                          uint32_t ecn_ce_pkts, bool mp_delay_mode, bool localized_ecmp_delay,
                                          bool global_bottleneck_loss, uint64_t now_ns)
{
    if (!p)
        return false;

    if (rtt_ns > 0u) {
        uint64_t stamp_now = (now_ns > 0u) ? now_ns : p->last_refill_ns;
        bool expired = (stamp_now >= p->min_rtt_stamp_ns && (stamp_now - p->min_rtt_stamp_ns) >= HARQ_MIN_RTT_WINDOW_NS);
        if (p->min_rtt_ns == 0u || rtt_ns <= p->min_rtt_ns || expired) {
            p->min_rtt_ns = rtt_ns;
            p->min_rtt_stamp_ns = stamp_now;
        }
        p->srtt_ns = (p->srtt_ns == 0u) ? rtt_ns : ((7u * p->srtt_ns + rtt_ns) / 8u);
        if (p->auto_target_qdelay && p->min_rtt_ns > 0u) {
            uint64_t adapt_qd = 2u * p->min_rtt_ns;
            if (p->max_rate_Bps > 0u) {
                uint64_t ser_floor_ns = (393216ULL * 1000000000ULL) / p->max_rate_Bps;
                if (ser_floor_ns > adapt_qd)
                    adapt_qd = ser_floor_ns;
            }
            if (adapt_qd < 350000ULL)
                adapt_qd = 350000ULL;
            if (adapt_qd > 2500000ULL)
                adapt_qd = 2500000ULL;
            p->target_qdelay_ns = adapt_qd;
        }
    }

    double ecn_frac = 0.0;
    if (rx_pkts > 0u && ecn_ce_pkts > 0u)
        ecn_frac = (ecn_ce_pkts >= rx_pkts) ? 1.0 : ((double)ecn_ce_pkts / (double)rx_pkts);

    p->ecn_alpha = (p->ecn_alpha == 0.0 && ecn_ce_pkts > 0u) ? (0.125 * ecn_frac) : (0.9375 * p->ecn_alpha + 0.0625 * ecn_frac);
    if (ecn_ce_pkts == 0u && p->ecn_alpha < 1e-4)
        p->ecn_alpha = 0.0;

    if (ecn_ce_pkts > 0u) {
        double sev_ecn = (ecn_frac > p->ecn_alpha) ? ecn_frac : p->ecn_alpha;
        if (sev_ecn < 0.05)
            sev_ecn = 0.05;
        if (sev_ecn > 0.80)
            sev_ecn = 0.80;
        p->cong_level = 0.60 * p->cong_level + 0.40 * sev_ecn;
        if (p->cong_level > 1.0)
            p->cong_level = 1.0;
    } else if (acked_bytes > 0u || rtt_ns > 0u) {
        p->cong_level *= 0.75;
        if (p->cong_level < 1e-3)
            p->cong_level = 0.0;
    }

    uint64_t cooldown_ns = (p->srtt_ns > 0u) ? p->srtt_ns : 50000ULL;
    if (cooldown_ns < 20000ULL)
        cooldown_ns = 20000ULL;
    if (cooldown_ns > 5000000ULL)
        cooldown_ns = 5000000ULL;
    bool in_cooldown = (now_ns > 0u && p->last_cut_ns > 0u && now_ns >= p->last_cut_ns && (now_ns - p->last_cut_ns) < cooldown_ns);

    uint64_t qdelay_ns = (rtt_ns > p->min_rtt_ns && p->min_rtt_ns > 0u) ? (rtt_ns - p->min_rtt_ns) : 0u;
    bool raw_delay_cong = (p->target_qdelay_ns > 0u && qdelay_ns > p->target_qdelay_ns);
    bool standing_overflow =
        (mp_delay_mode && global_bottleneck_loss && p->target_qdelay_ns > 0u && rtt_ns > 2u * p->target_qdelay_ns);
    bool ignore_loc_delay = (mp_delay_mode && localized_ecmp_delay && ecn_ce_pkts == 0u);
    /* localized ECMP delay is resolved by SWRR port deflection without cutting aggregate rate */
    bool delay_cong = (raw_delay_cong || standing_overflow) && !ignore_loc_delay;

    /* track dimensionless Swift/TIMELY delay gradient d_dot = dqdelay / dt = (R_in - C) / C */
    bool draining_sample = false;
    if (rtt_ns > 0u && !ignore_loc_delay) {
        bool long_idle = (now_ns > 0u && p->prev_qdelay_stamp_ns > 0u && now_ns > p->prev_qdelay_stamp_ns &&
                          (now_ns - p->prev_qdelay_stamp_ns) > 8u * cooldown_ns);
        if (!p->has_prev_qdelay || long_idle) {
            double ref_dt =
                (p->srtt_ns > 0u) ? (double)p->srtt_ns : ((p->target_qdelay_ns > 0u) ? (double)p->target_qdelay_ns : 50000.0);
            p->qdelay_vel = (double)qdelay_ns / ref_dt;
            if (p->qdelay_vel > 2.0)
                p->qdelay_vel = 2.0;
            p->prev_qdelay_ns = qdelay_ns;
            p->prev_qdelay_stamp_ns = now_ns;
            p->has_prev_qdelay = true;
        } else if (now_ns == 0u || p->prev_qdelay_stamp_ns == 0u || now_ns >= p->prev_qdelay_stamp_ns + 1000ULL) {
            draining_sample = (qdelay_ns < p->prev_qdelay_ns);
            double dt_ns = (now_ns > p->prev_qdelay_stamp_ns && p->prev_qdelay_stamp_ns > 0u)
                               ? (double)(now_ns - p->prev_qdelay_stamp_ns)
                               : ((p->srtt_ns > 0u) ? (double)p->srtt_ns : 50000.0);
            double inst_ddot = ((double)qdelay_ns - (double)p->prev_qdelay_ns) / dt_ns;
            if (inst_ddot < -2.0)
                inst_ddot = -2.0;
            if (inst_ddot > 2.0)
                inst_ddot = 2.0;
            /* ignore positive slope from pre-cut packets still draining out during 1-RTT cooldown */
            if (!in_cooldown || inst_ddot < 0.0)
                p->qdelay_vel = 0.50 * p->qdelay_vel + 0.50 * inst_ddot;
            p->prev_qdelay_ns = qdelay_ns;
            p->prev_qdelay_stamp_ns = now_ns;
        } else {
            draining_sample = (qdelay_ns < p->prev_qdelay_ns);
        }
        if (!raw_delay_cong && !standing_overflow && ecn_ce_pkts == 0u)
            p->has_prior_cut = false;
    }

    bool hold_draining = false;
    if (mp_delay_mode && delay_cong && ecn_ce_pkts == 0u && !standing_overflow && rtt_ns > 0u && p->has_prior_cut &&
        draining_sample && p->qdelay_vel <= -0.02) {
        hold_draining = true;
    }

    if (mp_delay_mode) {
        if (ignore_loc_delay) {
            p->delay_cong_level = 0.0;
        } else if (hold_draining && !global_bottleneck_loss) {
            p->delay_cong_level *= 0.85;
            if (p->delay_cong_level < 1e-3)
                p->delay_cong_level = 0.0;
        } else if (delay_cong && (global_bottleneck_loss || qdelay_ns > 2u * p->target_qdelay_ns)) {
            double sev_clamp = (raw_delay_cong && rtt_ns > 0u) ? ((double)(qdelay_ns - p->target_qdelay_ns) / (double)rtt_ns) : 0.0;
            if (sev_clamp < 0.05)
                sev_clamp = 0.05;
            if (sev_clamp > 0.85)
                sev_clamp = 0.85;
            if (global_bottleneck_loss && sev_clamp < 0.70)
                sev_clamp = 0.70;
            p->delay_cong_level = 0.35 * p->delay_cong_level + 0.65 * sev_clamp;
            if (global_bottleneck_loss && p->delay_cong_level < 0.55)
                p->delay_cong_level = 0.55;
            if (p->delay_cong_level > 1.0)
                p->delay_cong_level = 1.0;
        } else if (!(rtt_ns == 0u && global_bottleneck_loss && p->delay_cong_level > 0.0)) {
            p->delay_cong_level *= 0.75;
            if (p->delay_cong_level < 1e-3)
                p->delay_cong_level = 0.0;
        }
    }

    /* hold cwnd and rate steady while a post-burst queue is actively draining (d_dot < 0) */
    if (hold_draining)
        return false;

    if (ecn_ce_pkts > 0u || delay_cong) {
        double sev_ecn = (ecn_ce_pkts > 0u) ? ((ecn_frac > p->ecn_alpha) ? ecn_frac : p->ecn_alpha) : 0.0;
        double sev_del = (raw_delay_cong && rtt_ns > 0u) ? ((double)(qdelay_ns - p->target_qdelay_ns) / (double)rtt_ns) : 0.0;
        if (mp_delay_mode && !in_cooldown && delay_cong && p->qdelay_vel > 0.0) {
            double v_boost = (p->qdelay_vel > 1.0) ? 1.0 : p->qdelay_vel;
            sev_del *= (1.0 + 0.35 * v_boost);
        }
        if (mp_delay_mode && delay_cong && global_bottleneck_loss && sev_del < 0.40)
            sev_del = 0.40;
        double sev = (sev_ecn > sev_del) ? sev_ecn : sev_del;
        if (sev < 0.05)
            sev = 0.05;
        if (sev > 0.80)
            sev = 0.80;

        double factor = 1.0 - 0.5 * sev;
        if (in_cooldown) {
            if (sev <= p->cut_sev + 0.05)
                return false;
            /* apply only the incremental ratio so cumulative cut over 1 RTT matches max_sev */
            factor /= (1.0 - 0.5 * p->cut_sev);
            p->cut_sev = sev;
        } else {
            p->target_rate_Bps = p->rate_Bps;
            p->target_cwnd_bytes = p->cwnd_bytes;
            p->fast_rec_steps = 0u;
            p->rec_acked_bytes = 0u;
            p->last_cut_ns = now_ns;
            p->last_rec_ns = now_ns;
            p->cut_sev = sev;
            p->has_prior_cut = true;
            p->qdelay_vel = 0.0;
        }

        uint64_t next_cwnd = (uint64_t)((double)p->cwnd_bytes * factor + 0.5);
        if (next_cwnd < p->min_cwnd_bytes)
            next_cwnd = p->min_cwnd_bytes;
        p->cwnd_bytes = next_cwnd;

        uint64_t next_rate = (uint64_t)((double)p->rate_Bps * factor + 0.5);
        if (next_rate < p->min_rate_Bps)
            next_rate = p->min_rate_Bps;
        p->rate_Bps = next_rate;

        if (p->tokens_bytes > (double)p->cwnd_bytes)
            p->tokens_bytes = (double)p->cwnd_bytes;
        return true;
    }

    if (acked_bytes == 0u)
        return false;

    if (p->cwnd_bytes >= p->target_cwnd_bytes) {
        uint64_t cwnd_inc = acked_bytes / 8u;
        if (cwnd_inc < 4096u)
            cwnd_inc = 4096u;
        p->cwnd_bytes = (p->max_cwnd_bytes - p->cwnd_bytes > cwnd_inc) ? (p->cwnd_bytes + cwnd_inc) : p->max_cwnd_bytes;
        p->target_cwnd_bytes = p->cwnd_bytes;
    }

    p->rec_acked_bytes += acked_bytes;
    uint64_t byte_quantum = p->cwnd_bytes / 2u;
    if (byte_quantum < 65536ULL)
        byte_quantum = 65536ULL;
    bool timer_due = (now_ns > 0u && now_ns >= p->last_rec_ns && (now_ns - p->last_rec_ns) >= cooldown_ns);
    if (now_ns == 0u || p->rec_acked_bytes >= byte_quantum || timer_due) {
        p->rec_acked_bytes = 0u;
        if (now_ns > 0u)
            p->last_rec_ns = now_ns;

        if (p->cwnd_bytes < p->target_cwnd_bytes) {
            uint64_t mid_cwnd = p->cwnd_bytes + (p->target_cwnd_bytes - p->cwnd_bytes + 1u) / 2u;
            p->cwnd_bytes = (mid_cwnd > p->max_cwnd_bytes) ? p->max_cwnd_bytes : mid_cwnd;
        }

        uint64_t r_ai = p->max_rate_Bps / 40u;
        if (r_ai < p->min_rate_Bps / 16u)
            r_ai = p->min_rate_Bps / 16u;
        if (r_ai == 0u)
            r_ai = 1u;

        if (p->fast_rec_steps < 5u && p->rate_Bps < p->target_rate_Bps) {
            p->rate_Bps += (p->target_rate_Bps - p->rate_Bps + 1u) / 2u;
            p->fast_rec_steps++;
        } else {
            p->target_rate_Bps = (p->max_rate_Bps - p->target_rate_Bps > r_ai) ? (p->target_rate_Bps + r_ai) : p->max_rate_Bps;
            if (p->rate_Bps < p->target_rate_Bps)
                p->rate_Bps += (p->target_rate_Bps - p->rate_Bps + 1u) / 2u;
        }
        if (p->max_rate_Bps - p->rate_Bps <= r_ai / 2u) {
            p->rate_Bps = p->max_rate_Bps;
            p->target_rate_Bps = p->max_rate_Bps;
        }
    }
    return false;
}

static inline bool harq_pacer_on_ack_mp(harq_pacer_t *p, uint64_t acked_bytes, uint64_t rtt_ns, uint32_t rx_pkts,
                                        uint32_t ecn_ce_pkts, bool localized_ecmp_delay, bool global_bottleneck_loss,
                                        uint64_t now_ns)
{
    return harq_pacer_on_ack_core(p, acked_bytes, rtt_ns, rx_pkts, ecn_ce_pkts, true, localized_ecmp_delay, global_bottleneck_loss,
                                  now_ns);
}

/* rate/cwnd backoff when repeated recovery rounds make zero RX progress under bottleneck loss (e.g. non-ECN UC) */
static inline bool harq_pacer_on_stall_loss(harq_pacer_t *p, uint64_t now_ns)
{
    if (!p)
        return false;
    uint64_t cooldown_ns = (p->srtt_ns > 0u) ? p->srtt_ns : 50000ULL;
    if (cooldown_ns < 20000ULL)
        cooldown_ns = 20000ULL;
    if (cooldown_ns > 5000000ULL)
        cooldown_ns = 5000000ULL;
    if (now_ns > 0u && p->last_cut_ns > 0u && now_ns >= p->last_cut_ns && (now_ns - p->last_cut_ns) < cooldown_ns)
        return false;

    p->target_rate_Bps = p->rate_Bps;
    p->target_cwnd_bytes = p->cwnd_bytes;
    p->fast_rec_steps = 0u;
    p->rec_acked_bytes = 0u;
    p->last_cut_ns = now_ns;
    p->last_rec_ns = now_ns;
    p->cut_sev = 0.50;
    p->has_prior_cut = true;
    p->qdelay_vel = 0.0;

    uint64_t next_cwnd = (p->cwnd_bytes * 3u) / 4u;
    if (next_cwnd < p->min_cwnd_bytes)
        next_cwnd = p->min_cwnd_bytes;
    p->cwnd_bytes = next_cwnd;

    uint64_t next_rate = (p->rate_Bps * 3u) / 4u;
    if (next_rate < p->min_rate_Bps)
        next_rate = p->min_rate_Bps;
    p->rate_Bps = next_rate;

    if (p->tokens_bytes > (double)p->cwnd_bytes)
        p->tokens_bytes = (double)p->cwnd_bytes;
    return true;
}

static inline bool harq_pacer_on_ack_at(harq_pacer_t *p, uint64_t acked_bytes, uint64_t rtt_ns, uint32_t rx_pkts,
                                        uint32_t ecn_ce_pkts, uint64_t now_ns)
{
    return harq_pacer_on_ack_core(p, acked_bytes, rtt_ns, rx_pkts, ecn_ce_pkts, false, false, false, now_ns);
}

static inline bool harq_pacer_on_ack(harq_pacer_t *p, uint64_t acked_bytes, uint64_t rtt_ns, uint32_t rx_pkts, uint32_t ecn_ce_pkts)
{
    return harq_pacer_on_ack_at(p, acked_bytes, rtt_ns, rx_pkts, ecn_ce_pkts, 0u);
}

static inline uint32_t harq_clamp_proactive_parity(uint32_t raw_p0, double cong_level)
{
    if (raw_p0 == 0u || !(cong_level > 0.05))
        return raw_p0;
    if (cong_level >= 0.45)
        return 0u;
    double scale = 1.0 - ((cong_level - 0.05) / 0.40);
    return (uint32_t)((double)raw_p0 * scale);
}

/* preserve rank margin on any repairs sent after ECN clamping */
static inline uint32_t harq_paced_iid_parity(uint32_t K, double loss_ewma, uint32_t rank_slack, uint32_t max_parity,
                                             double cong_level, uint32_t *out_clamped)
{
    uint32_t raw = harq_iid_parity(K, loss_ewma, rank_slack, max_parity);
    uint32_t margin = (raw > rank_slack) ? rank_slack : 0u;
    uint32_t adj = harq_clamp_proactive_parity(raw - margin, cong_level);
    if (adj > 0u)
        adj += margin;
    if (out_clamped)
        *out_clamped = raw - adj;
    return adj;
}

static inline bool harq_update_port_weights(int32_t *weights, uint32_t num_ports, uint32_t hot_port_mask, int32_t max_w)
{
    if (!weights || num_ports == 0u || max_w <= 1)
        return false;
    bool nonuniform = false;
    for (uint32_t p = 0; p < num_ports; p++) {
        bool hot = (p < 32u) && (((hot_port_mask >> p) & 1u) != 0u);
        if (hot) {
            weights[p] = (weights[p] > 2) ? (weights[p] / 2) : 1;
        } else if (weights[p] < max_w) {
            weights[p]++;
        }
        if (weights[p] != max_w)
            nonuniform = true;
    }
    return nonuniform;
}

#endif
