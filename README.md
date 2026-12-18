# tile-delta-lab

**Chỉ tính phần thay đổi — nhưng phần thay đổi đó tốn bao nhiêu, và khi nào detector nói dối?**

StreamDelta (arXiv:2612.28013, 17/12/2026) làm chi phí mỗi khung hình của
video LLM streaming tỉ lệ với thay đổi thị giác: detector trong không gian
pixel tìm vùng đổi, encoder chỉ tính lại vùng đó, LM chỉ append token đã
đổi. Tác giả báo median 6% khung hình giám sát đổi mỗi giây, throughput
Qwen3.5-4B ×3,2, một H100 phục vụ 64 stream real-time thay 26.

Repo này tách riêng **tầng detector** để đo đường cong vận hành của nó —
tỉ lệ tile phải xử lý lại vs recall sự kiện — trên scene giám sát tổng hợp
có ground truth, không cần GPU hay model. Python thuần, không thư viện.

*English summary: a dependency-free simulation of the pixel-space change
detector in front of a streaming video model (StreamDelta-style). Synthetic
surveillance scenes with ground-truth object boxes; three reference
strategies (previous frame / median-offset corrected / EMA background);
measures processed-tile fraction vs event recall under noise, illumination
cycles, camera jitter, slow and faint objects, tile size and halo.*

## Chạy

```bash
python3 -m unittest discover -s tests      # 12 test
python3 benchmarks/bench_tile_delta.py     # ~2 phút, in mọi bảng dưới đây
```

## Kết quả chính (scene 192×144, 3 vật chuyển động, 240 khung, seed cố định)

**1. Ngưỡng có vách đá ở sàn nhiễu.** Nhiễu cảm biến σ=3 cho mean-abs-diff
giữa hai khung tĩnh ≈3,39. Ngưỡng 3,0 cờ 99,4% tile (xử lý 100%); ngưỡng
4,0 rơi xuống cờ 8,5%, recall 1,000; 4,5 recall 0,996; 8,0 recall 0,803;
10,0 recall 0,618. Cửa sổ ngưỡng dùng được hẹp và nằm ngay trên sàn nhiễu —
ngưỡng cố định không theo ước lượng nhiễu là mong manh: σ=10 thì **mọi**
chiến lược cờ 100% tile ở ngưỡng 4,5 (sàn nhiễu ≈11,3).

**2. Halo, không phải detector, chi phối chi phí.** Tile 16 halo 0: xử lý
8,1% tile, recall 0,996. Halo 1 (encoder cần ngữ cảnh quanh vùng đổi):
31,9% — gấp 4 lần. Tile 8 halo 1: 14,0% với recall 1,000. Độ mịn token của
encoder quan trọng hơn độ nhạy của detector.

**3. Mỗi chiến lược tham chiếu gãy một kiểu:**

| Điều kiện | prev | median | ema |
|---|---|---|---|
| sạch (xử lý / recall) | 0,319 / 0,996 | 0,319 / 0,996 | 0,527 / 1,000 |
| chu kỳ sáng A=30, T=40 | 0,694 / 0,999 | **0,319 / 0,996** | 0,979 / 1,000 |
| rung camera ±1px | 0,824 / 0,999 | 0,824 / 0,999 | 0,922 / 1,000 |
| vật chậm 0,4px/khung | 0,059 / 0,502 | 0,059 / 0,502 | 0,211 / **0,996** |
| vật nhỏ mờ 6×6, tương phản 25 | 0,072 / 0,916 | 0,072 / 0,916 | 0,133 / 0,824 |

- Trừ offset trung vị sửa **đúng tuyệt đối** chu kỳ sáng toàn cục (số liệu
  trùng hệt scene sạch) — rẻ và nên luôn bật.
- Rung camera ±1px trên nền có vân giết mọi chiến lược (cờ 76–86% tile):
  ổn định hình ảnh / bù chuyển động là tiền điều kiện, không phải tùy chọn.
- Nền EMA là cách duy nhất thấy vật chậm (recall 0,996 vs 0,502) nhưng trả
  giá ở mọi điều kiện khác: false tile 7,18/khung ngay cả khi sạch (vệt sau
  vật), và sụp dưới chu kỳ sáng vì nền luôn trễ pha.
- Vật nhỏ mờ vẫn bắt được 0,916 bằng diff khung trước — mean-abs theo tile
  không tệ như lo ngại, miễn tương phản × diện tích phủ tile đủ lớn.

**4. Vật dừng lại: hấp thụ hay không.** EMA không hấp thụ tile đã cờ: vật
dừng bị cờ 4,00 tile/khung vĩnh viễn, recall 1,000. Hấp thụ tile đã cờ:
chi phí về 0 khi dừng nhưng recall toàn cảnh rơi 0,548 (vật dừng thành vô
hình) và khi vật rời đi để lại bóng ma 6,88 tile cờ/khung so 4,97. Không có
lựa chọn đúng tuyệt đối — tùy hệ thống coi "vật đứng yên" là sự kiện hay nền.

**5. Chi phí cố định quyết định speedup thật.** Ở điểm vận hành sạch
(xử lý 31,9%): speedup 3,13× nếu không có chi phí cố định, 2,58× ở 10%,
1,91× ở 30%. Đảo ngược số liệu StreamDelta (×3,2): nếu tỉ lệ xử lý thật là
6% thì chi phí cố định hàm ý ≈27% chi phí khung đầy đủ; nếu halo đẩy xử lý
lên 15% thì cố định hàm ý ≈19%. Detector rẻ không tự cho speedup lớn —
phần không co lại được (detector, scheduling, LM decode) mới là trần.

## Giới hạn

Scene tổng hợp: vật chữ nhật tương phản đều, nền vân cố định, nhiễu
Gaussian độc lập từng pixel. Số liệu đo *cơ chế* (vách sàn nhiễu, giá halo,
kiểu gãy của từng tham chiếu), không dự đoán con số trên video thật hay
trên encoder/LLM thật. Recall tính theo object-frame có ít nhất một tile cờ
chạm hộp vật — chưa đo chất lượng token sau khi append.

## Cấu trúc

- `tile_delta/scene.py` — sinh scene giám sát tổng hợp + ground truth hộp vật
  (nhiễu, chu kỳ sáng, rung camera, vật dừng/rời đi).
- `tile_delta/detector.py` — detector tile-diff 3 chiến lược, halo, metric
  recall/chi phí + mô hình speedup theo chi phí cố định.
- `benchmarks/bench_tile_delta.py` — 5 bảng đo ở trên, tái lập từ seed.
- `tests/test_tile_delta.py` — 12 test hành vi.

## Nguồn

- StreamDelta: Computing Only What Changes in Streaming Video LLMs,
  arXiv:2612.28013 (nộp 17/12/2026). Số liệu ×3,2 / 64 stream / 6% là của
  tác giả công bố, repo này không tái lập hệ thống của họ.
