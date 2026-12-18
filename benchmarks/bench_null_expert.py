"""Benchmark: null-expert adaptive-compute MoE (NuXS-style).

Run: python3 benchmarks/bench_null_expert.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tile_delta.null_expert import (  # noqa: E402
    calibrate_bias,
    controller_trace,
    dropped_value_fraction,
    implied_fixed_fraction,
    latency_proxy,
    make_slots,
    mask_at_bias,
    mask_oracle,
    mask_per_token_cap,
    mask_random,
    null_fraction,
    null_profile,
    realized_share,
    schedule_null_aware,
    schedule_padded,
)

K, E, D = 8, 64, 8


def table1_calibration():
    print("== 1. Hiệu chỉnh bias null: đạt mục tiêu, zero-init thì không ==")
    slots = make_slots()
    print(f"bias=0 (zero-init): null {null_fraction(slots, 0.0):.3f}")
    for target in (0.25, 0.5, 0.75):
        b = calibrate_bias(slots, target)
        print(f"mục tiêu {target:.2f}: bias {b:.4f} -> null "
              f"{null_fraction(slots, b):.4f}")


def table2_dropped_value():
    print("\n== 2. Giá trị thật bị bỏ theo tỉ lệ null (thấp = tốt) ==")
    slots = make_slots()
    print("null | calibrated | oracle | cap/token | random")
    for target in (0.25, 0.5, 0.75):
        calib = dropped_value_fraction(
            slots, mask_at_bias(slots, calibrate_bias(slots, target)))
        oracle = dropped_value_fraction(slots, mask_oracle(slots, target))
        cap = dropped_value_fraction(
            slots, mask_per_token_cap(slots, target, K))
        rand = dropped_value_fraction(slots, mask_random(slots, target))
        print(f"{target:.2f} | {calib:.4f}     | {oracle:.4f} | "
              f"{cap:.4f}    | {rand:.4f}")


def table3_prediction_noise():
    print("\n== 3. Nhiễu dự đoán của router (null 50%) ==")
    for pn in (0.0, 0.25, 0.45, 0.8, 1.5):
        slots = make_slots(pred_noise=pn)
        calib = dropped_value_fraction(
            slots, mask_at_bias(slots, calibrate_bias(slots, 0.5)))
        oracle = dropped_value_fraction(slots, mask_oracle(slots, 0.5))
        print(f"pred_noise {pn:.2f}: bỏ {calib:.4f} (oracle {oracle:.4f}, "
              f"tỉ lệ {calib / oracle:.3f})")


def table4_profile():
    print("\n== 4. Null rơi vào đâu ==")
    slots = make_slots()
    for target in (0.25, 0.5, 0.75):
        p = null_profile(
            slots, mask_at_bias(slots, calibrate_bias(slots, target)), K)
        print(f"null {target:.2f}: dễ {p.null_frac_easy:.3f} khó "
              f"{p.null_frac_hard:.3f} | slot đầu {p.null_frac_first_slot:.3f} "
              f"slot cuối {p.null_frac_last_slot:.3f} | token mất hết "
              f"{p.tokens_all_null:.3f}, giữ hết {p.tokens_all_real:.3f}")


def table5_heterogeneity():
    print("\n== 5. Thích ứng thắng cap cứng nhờ độ không đồng đều nhu cầu ==")
    for label, kw in (("đồng đều", dict(hard_frac=0.5, need_easy=0.8,
                                        need_hard=0.9)),
                      ("mặc định", dict()),
                      ("lệch mạnh", dict(hard_frac=0.1, need_easy=0.1,
                                         need_hard=3.0))):
        slots = make_slots(**kw)
        calib = dropped_value_fraction(
            slots, mask_at_bias(slots, calibrate_bias(slots, 0.5)))
        cap = dropped_value_fraction(
            slots, mask_per_token_cap(slots, 0.5, K))
        print(f"{label}: calibrated {calib:.4f} vs cap {cap:.4f} "
              f"({cap / calib:.2f}x)")


def table6_drift_controller():
    print("\n== 6. Trôi phân phối + bộ điều khiển hiệu chỉnh lại ==")
    bias = calibrate_bias(make_slots(seed=1), 0.5)
    shifted = make_slots(seed=2, need_easy=0.6, need_hard=3.2)
    print(f"bias hiệu chỉnh ở phân phối cũ -> null trên phân phối mới "
          f"(nhu cầu x2,4): {null_fraction(shifted, bias):.3f} (mục tiêu 0.50)")
    batches = [make_slots(n_tokens=2000, seed=100 + i,
                          need_easy=0.6, need_hard=3.2) for i in range(10)]
    for gain in (0.6, 2.0, 4.0):
        trace = controller_trace(batches, 0.5, bias, gain=gain)
        print(f"gain {gain}: " + " ".join(f"{y:.3f}" for _, y in trace))


def table7_scheduling():
    print("\n== 7. Lịch padded vs null-aware (8192 token, null 50%) ==")
    for skew in (0.0, 0.8, 1.2):
        slots = make_slots(n_tokens=8192, expert_skew=skew)
        mask = mask_at_bias(slots, calibrate_bias(slots, 0.5))
        pad = schedule_padded(slots, E, D)
        bal = schedule_null_aware(slots, mask, E, D, balance=True)
        sta = schedule_null_aware(slots, mask, E, D, balance=False)
        print(f"skew {skew}: padded xử lý {pad.processed} bỏ tràn "
              f"{pad.dropped_overflow} msg {pad.messages} | null-aware "
              f"xử lý {bal.processed} msg {bal.messages} | tải max thiết bị "
              f"cân bằng {bal.max_device_load} / tĩnh {sta.max_device_load} "
              f"(mean {bal.mean_device_load:.0f})")
    print("-- bucket static-shape theo cỡ batch (null 50%) --")
    for tokens in (16, 64, 256, 1024, 8192):
        slots = make_slots(n_tokens=tokens, seed=11)
        mask = mask_at_bias(slots, calibrate_bias(slots, 0.5))
        row = []
        for bucket in (64, 256, 1024):
            na = schedule_null_aware(slots, mask, E, D, bucket=bucket)
            row.append(f"b{bucket}: {na.processed} "
                       f"({na.processed / max(1, na.messages):.2f}x thật)")
        print(f"T={tokens}: thật {sum(1 for m in mask if not m)} | "
              + " | ".join(row))


def table8_latency_inversion():
    print("\n== 8. Latency proxy + đảo ngược số công bố NuXS ==")
    slots = make_slots(n_tokens=8192)
    pad = schedule_padded(slots, E, D)
    exact = schedule_null_aware(slots, [False] * len(slots), E, D, bucket=1)
    for target in (0.25, 0.5, 0.75):
        mask = mask_at_bias(slots, calibrate_bias(slots, target))
        na = schedule_null_aware(slots, mask, E, D)
        vs_pad = latency_proxy(na.max_device_load / pad.max_device_load,
                               na.messages / pad.messages)
        vs_exact = latency_proxy(na.max_device_load / exact.max_device_load,
                                 na.messages / exact.messages)
        print(f"null {target:.2f}: latency so padded {vs_pad:.3f} "
              f"(giảm {1 - vs_pad:.1%}), so all-real chính xác "
              f"{vs_exact:.3f} (giảm {1 - vs_exact:.1%})")
    fixed = implied_fixed_fraction(0.5, 0.436)
    print(f"NuXS: null 50% lý tưởng FLOPs giảm 43,6% -> phần cố định "
          f"không co được = {fixed:.1%} của lớp MoE")
    for label, saving in (("training 32K", 0.352), ("serving FP8 thấp", 0.341),
                          ("serving FP8 cao", 0.396),
                          ("serving BF16 thấp", 0.393),
                          ("serving BF16 cao", 0.436)):
        print(f"  {label}: giảm {saving:.1%} = "
              f"{realized_share(saving, 0.436):.1%} của lý tưởng")


if __name__ == "__main__":
    table1_calibration()
    table2_dropped_value()
    table3_prediction_noise()
    table4_profile()
    table5_heterogeneity()
    table6_drift_controller()
    table7_scheduling()
    table8_latency_inversion()
