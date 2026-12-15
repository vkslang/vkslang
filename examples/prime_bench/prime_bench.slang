// =============================================================================
// prime_bench.slang: Deterministic 64-bit Miller-Rabin prime search benchmark
//
// Purpose:
//   Tests `count` consecutive odd 64-bit integers `n = base + 2 * idx` using
//   64-bit Montgomery modular exponentiation (the core primitive of RSA) and
//   deterministic 7-base Miller-Rabin primality testing.
//   Each workgroup reduces its prime count and XOR checksum in shared memory
//   so the host receives compact, verifiable results with zero global atomics.
// =============================================================================

static const uint kThreadsPerGroup = 256u;

public struct PrimeBenchIn {
    public uint64_t base;   // Starting odd 64-bit integer (must satisfy 31 < base and n < 2^63)
    public uint     count;  // Number of odd candidates to test
};

public struct PrimeBenchOut {
    public uint64_t* wg_summary; // [2 * num_wg]: { prime_count, xor_hash } per workgroup
};

groupshared uint64_t s_count[kThreadsPerGroup];
groupshared uint64_t s_xor[kThreadsPerGroup];

// Exact 64x64 -> 128-bit unsigned multiplication using 32-bit limbs.
void mul128(uint64_t a, uint64_t b, out uint64_t hi, out uint64_t lo) {
    uint64_t a0 = a & 0xFFFFFFFFULL;
    uint64_t a1 = a >> 32;
    uint64_t b0 = b & 0xFFFFFFFFULL;
    uint64_t b1 = b >> 32;

    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;

    uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

// Montgomery multiplication: computes (a * b * 2^-64) mod n for odd n < 2^63.
uint64_t mont_mul(uint64_t a, uint64_t b, uint64_t n, uint64_t n_neg_inv) {
    uint64_t hi, lo;
    mul128(a, b, hi, lo);

    uint64_t m = lo * n_neg_inv;
    uint64_t mn_hi, mn_lo;
    mul128(m, n, mn_hi, mn_lo);

    uint64_t carry = (lo != 0ULL) ? 1ULL : 0ULL;
    uint64_t u = hi + mn_hi + carry;
    return (u >= n) ? (u - n) : u;
}

// Montgomery modular exponentiation: computes (base_m^exp) in Montgomery domain.
uint64_t mont_pow(uint64_t base_m, uint64_t exp, uint64_t n, uint64_t n_neg_inv, uint64_t one_m) {
    uint64_t res = one_m;
    uint64_t cur = base_m;
    uint64_t e = exp;
    while (e > 0ULL) {
        if ((e & 1ULL) != 0ULL) {
            res = mont_mul(res, cur, n, n_neg_inv);
        }
        e >>= 1ULL;
        if (e != 0ULL) {
            cur = mont_mul(cur, cur, n, n_neg_inv);
        }
    }
    return res;
}

bool mr_witness_mont(uint64_t a_m, uint64_t d, uint s, uint64_t n,
                     uint64_t n_neg_inv, uint64_t one_m, uint64_t minus_one_m) {
    uint64_t x = mont_pow(a_m, d, n, n_neg_inv, one_m);
    if (x == one_m || x == minus_one_m) return true;
    for (uint r = 1u; r < s; ++r) {
        x = mont_mul(x, x, n, n_neg_inv);
        if (x == minus_one_m) return true;
    }
    return false;
}

bool is_prime_u64(uint64_t n) {
    if (n < 2ULL) return false;
    if (n == 2ULL || n == 3ULL || n == 5ULL || n == 7ULL ||
        n == 11ULL || n == 17ULL || n == 31ULL) return true;
    if ((n & 1ULL) == 0ULL) return false;

    // Fast 32-bit divisibility filter for {3, 5, 17} (2^32 - 1 = 3 * 5 * 17 * ...)
    // and {7, 11, 31} (2^30 - 1 = 3^2 * 7 * 11 * 31 * ...), avoiding 64-bit divisions.
    uint64_t s32 = (n & 0xFFFFFFFFULL) + (n >> 32);
    uint r32 = uint(s32 & 0xFFFFFFFFULL) + uint(s32 >> 32);
    if ((r32 % 3u) == 0u || (r32 % 5u) == 0u || (r32 % 17u) == 0u) return false;

    uint c30 = uint(n & 0x3FFFFFFFULL) + uint((n >> 30) & 0x3FFFFFFFULL) + uint(n >> 60);
    if ((c30 % 7u) == 0u || (c30 % 11u) == 0u || (c30 % 31u) == 0u) return false;

    // Factor n - 1 = d * 2^s.
    uint64_t nm1 = n - 1ULL;
    uint lo = uint(nm1);
    uint s = (lo != 0u) ? firstbitlow(lo) : (32u + firstbitlow(uint(nm1 >> 32)));
    uint64_t d = nm1 >> s;

    // -n^-1 mod 2^64 via 5 Newton-Raphson iterations (starts with 3 bits since n^2 == 1 mod 8).
    uint64_t inv = n;
    inv *= (2ULL - n * inv);
    inv *= (2ULL - n * inv);
    inv *= (2ULL - n * inv);
    inv *= (2ULL - n * inv);
    inv *= (2ULL - n * inv);
    uint64_t n_neg_inv = 0ULL - inv;

    // Compute 2^64 mod n without 64-bit division: start at 2^msb (< n) and double (64 - msb) times.
    uint hi32 = uint(n >> 32);
    uint msb = (hi32 != 0u) ? (32u + firstbithigh(hi32)) : firstbithigh(uint(n));
    uint64_t one_m = 1ULL << msb;
    uint shifts = 64u - msb;
    for (uint k = 0u; k < shifts; ++k) {
        one_m += one_m;
        if (one_m >= n) one_m -= n;
    }
    uint64_t minus_one_m = n - one_m;

    // Base 2 check first without computing R^2 mod n (filters >99.9% of remaining composites).
    uint64_t two_m = one_m + one_m;
    if (two_m >= n) two_m -= n;
    if (!mr_witness_mont(two_m, d, s, n, n_neg_inv, one_m, minus_one_m)) return false;

    // Compute R^2 mod n = (2^128 mod n) only for base-2 pseudoprimes / primes.
    uint64_t r2 = one_m;
    for (uint k = 0u; k < 64u; ++k) {
        r2 += r2;
        if (r2 >= n) r2 -= n;
    }

    static const uint64_t kBases[6] = {
        325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL
    };
    for (uint b = 0u; b < 6u; ++b) {
        uint64_t a = kBases[b];
        if (a >= n) a %= n;
        if (a == 0ULL) continue;
        uint64_t a_m = mont_mul(a, r2, n, n_neg_inv);
        if (!mr_witness_mont(a_m, d, s, n, n_neg_inv, one_m, minus_one_m)) return false;
    }
    return true;
}

[shader("compute")][numthreads(256, 1, 1)]
void prime_search(uint3 group_id : SV_GroupID,
                  uint local_id  : SV_GroupIndex,
                  uniform PrimeBenchIn input,
                  uniform PrimeBenchOut output) {
    uint wg_idx = group_id.y * 65535u + group_id.x;
    uint idx = wg_idx * kThreadsPerGroup + local_id;

    uint64_t found = 0ULL;
    uint64_t xval  = 0ULL;
    if (idx < input.count) {
        uint64_t n = input.base + uint64_t(idx) * 2ULL;
        if (is_prime_u64(n)) {
            found = 1ULL;
            xval  = n;
        }
    }

    s_count[local_id] = found;
    s_xor[local_id]   = xval;

    for (uint stride = kThreadsPerGroup >> 1u; stride > 0u; stride >>= 1u) {
        GroupMemoryBarrierWithGroupSync();
        if (local_id < stride) {
            s_count[local_id] += s_count[local_id + stride];
            s_xor[local_id]   ^= s_xor[local_id + stride];
        }
    }

    if (local_id == 0u) {
        output.wg_summary[wg_idx * 2u + 0u] = s_count[0];
        output.wg_summary[wg_idx * 2u + 1u] = s_xor[0];
    }
}
