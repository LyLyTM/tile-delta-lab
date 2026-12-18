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
python3 -m unittest discover -s tests      # 316 test
python3 benchmarks/bench_tile_delta.py     # ~2 phút, bảng tile-diff
python3 benchmarks/bench_trace_events.py   # ~16 giây, bảng anchor/candidate
python3 benchmarks/bench_ray_lift.py       # ~34 giây, bảng rank-one/multi-head
python3 benchmarks/bench_simplex_flow.py   # ~80 giây, bảng khôi phục posterior simplex
python3 benchmarks/bench_phase_moe.py      # ~100 giây, bảng expert explosion theo pha
python3 benchmarks/bench_decision_router.py # ~45 giây, bảng hiệu chuẩn/abstain decision router
python3 benchmarks/bench_reanchor.py        # ~20 giây, bảng tái neo thích ứng DARC-style
python3 benchmarks/bench_cluster_attention.py # ~38 giây, bảng ước lượng attention cụm bậc hai
python3 benchmarks/bench_staged_search.py  # ~18 giây, bảng tìm kiếm theo giai đoạn
python3 benchmarks/bench_kv_precision.py   # ~10 giây, bảng nén KV hỗn hợp độ chính xác
python3 benchmarks/bench_append_distortion.py # ~50 giây, bảng méo quan sát khi append
python3 benchmarks/bench_seal_kv.py          # ~15 giây, bảng sealed-block/offset/trellis
python3 benchmarks/bench_pano_patches.py     # ~30 giây, bảng hình học patch cầu
python3 benchmarks/bench_shortlist_correction.py # ~10 giây, bảng sửa serial shortlist
python3 benchmarks/bench_null_expert.py       # ~6 giây, bảng null expert MoE
python3 benchmarks/bench_tool_kv.py           # ~14 giây, bảng forecast-overlap KV
python3 benchmarks/bench_delta_softmax.py     # ~70 giây, bảng xóa chọn lọc theo khóa
python3 benchmarks/bench_ark_routing.py       # ~35 giây, bảng định tuyến kernel Ark
python3 benchmarks/bench_depth_interaction.py # ~31 giây, bảng tương tác attention→MLP theo độ sâu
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

## v0.2.0 — Cứu sự kiện yếu bằng quỹ đạo (TraCE-style)

TraCE (arXiv:2612.28083, 17/12/2026) phát hiện vật tí hon bằng event
camera: tách **anchor** (sự kiện hai đầu tin cậy, định nghĩa quỹ đạo)
khỏi **candidate** (sự kiện yếu, chỉ được nhận nếu khớp hình học quỹ đạo
anchor — và không bao giờ được định hình quỹ đạo đã nhận mình). Tác giả
báo IoU 89,61% trên EV-UAV, hơn đối thủ tốt nhất 10,59 điểm. Module
`tile_delta/trace_events.py` mô phỏng tầng gán sự kiện đó: 3 vật tí hon
phát sự kiện chập chờn (65% yếu), nền phát 8 sự kiện yếu/bước + 2% giả
tin cậy; mọi ô trung bình 20 seed.

**1. Ngưỡng điểm thuần không có điểm vận hành tốt.** τ=0,25: recall 0,923
nhưng precision 0,304 (325 sự kiện giả/stream); τ=0,55 tốt nhất theo F1
cũng chỉ 0,600; τ=0,75 (chỉ anchor) recall 0,367. Rescue anchor/candidate:
**P 0,985 / R 0,859 / F1 0,915, chỉ 2,1 sự kiện giả** — hình học quỹ đạo
làm việc mà điểm số không làm được, vì sự kiện yếu của vật và của nền
chồng lấn hoàn toàn theo điểm.

**2. Nền dày giết ngưỡng, chỉ làm rescue mòn chậm.** Nền 40 sự kiện/bước:
ngưỡng τ=0,4 precision 0,111 (820 giả), rescue vẫn F1 0,810 (16 giả).
Nhưng rescue không miễn nhiễm: sự kiện nền rơi đúng vào ống bán kính
2,5px quanh quỹ đạo thì được nhận — precision 0,996 → 0,876 khi nền
2 → 40/bước.

**3. Rescue chết khi thiếu anchor.** Tỉ lệ sự kiện mạnh của vật 0,35 →
0,2 → 0,1: recall rescue 0,859 → 0,563 → **0,195** (precision vẫn 0,93+).
Không đủ anchor qua bộ lọc mảnh (≥4 anchor, span ≥10) thì không có quỹ
đạo để cứu ai — đây là chế độ gãy chính, và nó im lặng: hệ thống báo
precision đẹp trong khi bỏ sót 80% vật. Ngược lại lọc mảnh là thứ giết
anchor giả: min_anchors 1 → 4 cắt sự kiện giả 12,1 → 2,1, nhưng đẩy lên
8 thì recall rơi 0,796 vì quỹ đạo thật ngắn bị loại oan.

**4. Quỹ đạo cong và sàn candidate là hai trần cứng.** Vật quay
0,02 rad/bước: recall 0,859 → 0,582 với fit tuyến tính toàn cục; fit cửa
sổ 8 anchor cứu một phần (0,601) nhưng trên vật thẳng lại hại (0,782 so
0,859 — phương sai fit ngắn). Và hình học không cứu được sự kiện không
được đề xuất: candidate_tau 0,15 → 0,25 → 0,4 cho recall
0,930 → 0,859 → 0,648 — đầu đề xuất candidate phải rộng, để hình học lọc.

**5. Ablation trung thực: cho candidate định hình quỹ đạo (feedback)
thắng nhẹ ở mô phỏng này.** Kể cả khi có tia decoy yếu tách dần khỏi vật
(bend 0,03–0,1 rad/bước), feedback vẫn hơn rescue thuần ~0,02 F1 vì fit
toàn cục pha loãng decoy và candidate thật giảm phương sai quỹ đạo. Tách
anchor/candidate của TraCE ở đây là bảo hiểm chưa phải trả phí đáng kể
(~0,01–0,03 recall) — giá trị của nó nằm ở chế độ candidate giả áp đảo
anchor cục bộ, mà mô phỏng này chưa chạm tới.


## v0.3.0 — Một tia, hai lớp vật: giới hạn rank-one (RayLift-style)

RayLift (arXiv:2612.26376, 16/12/2026) chỉ ra Lift-Splat-Shoot gán bản sao
feature trọng số vô hướng dọc mỗi tia camera nên biểu diễn mỗi tia hạng
≤1: vật tiền cảnh và vật bị che khác lớp trên cùng tia không tách được bằng
trọng số; RayLift học nhiều feature head mỗi tia + định tuyến optimal
transport theo hình học (45,4 RayIoU Occ3D-nuScenes, 36,6 mIoU
Occ3D-Waymo, hơn ALOcc 1,7/6,5 điểm — số liệu tác giả). Module
`tile_delta/ray_lift.py` mô phỏng cơ chế đó trên tia tổng hợp: feature ảnh
= prototype lớp tiền cảnh + `leak` × prototype lớp bị che + nhiễu, 6 lớp,
mỗi ô 4.000 tia.

**1. Rank-one là định lý, không phải chuyện chỉnh ngưỡng.** Trọng số vô
hướng dương không đổi được argmax theo độ sâu: lớp bị che đúng 0,025
(leak 0,3), đúng cả hai lớp 0,000. Leak tăng chỉ đổi *lớp nào thắng toàn
tia*: leak 1,2 thì tiền cảnh sụp 0,290, bị che lên 0,698, cả hai vẫn
0,000. Bias từng lớp cứu được tối đa phần của lớp được ưu ái (bị che
0,165 ở tail 0,02 ≈ 1/6), không cứu theo tia.

**2. Decoder phi tuyến biết độ sâu đọc được leak — nếu leak tồn tại.**
Độ lớn trọng số cho biết đang ở độ sâu nào, nên decoder có thể đổi luật:
tiền cảnh = lớp mạnh nhất, bị che = lớp mạnh thứ hai trong feature.
Leak 0 → bị che 0,185 (đoán lớp thứ hai); leak 0,3 → 0,432; leak 0,5 →
0,567, tiệm cận trần do nhiễu feature. Nhưng luật này giết tia cùng lớp
(vật kéo dài theo chiều sâu): same_class 1,0 thì rank-one đúng 0,999 còn
depth-aware đúng 0,000. Gate theo điểm lớp thứ hai (chỉ đổi lớp khi bằng
chứng đủ mạnh) là núm vặn đánh đổi: same_class 0,5, gate 0,6 nâng đúng cả
tia 0,219 → 0,479, nhưng cùng gate đó trên tia luôn khác lớp cắt 0,430 →
0,149. Không biết tỉ lệ tia cùng lớp thì không chọn được gate.

**3. Tia lân cận chỉ cứu khi đa số nhìn thấy lớp bị che.** Splat từ hàng
xóm: tỉ lệ hàng xóm thấy trực tiếp lớp bị che 0,45 → bị che đúng 0,000;
0,55 → 0,459; 0,65 → 1,000. Vách đá ở đa số, và tăng trọng số hàng xóm
gấp 16 lần (0,25 → 4,0) ở tỉ lệ 0,3 vẫn 0,000 — khuếch đại đa số tiền
cảnh ngang với thiểu số bị che. Đây là dạng số của câu trong paper:
rank-one cần "biến thiên bổ sung từ các tia xung quanh", và biến thiên đó
phải thắng được chính tiền cảnh.

**4. Multi-head thắng đúng chỗ rank-one thua, và gãy ở routing.** Hai
head + định tuyến Gaussian theo độ sâu lớp ước lượng: tiền cảnh 0,896 /
bị che 0,902 / cả tia 0,807 (head nhiễu 0,35). Nhưng: nhiễu định tuyến
0 → 5 bin cắt cả-tia 0,810 → 0,305; hai lớp cách nhau 1 bin chỉ còn
0,181 (cách ≥4 bin: 0,818+); kernel định tuyến rộng 6 bin còn 0,309;
nhiễu head 0,7 còn 0,331. Head ít hơn lớp thì lớp sâu nhất mất trắng
(3 lớp/2 head: lớp 3 đúng 0,020); head thừa hơn lớp lại giúp lớp sâu
nhất (2 lớp/4 head bị che 0,998) vì head trùng lớp trung bình hoá nhiễu
— lợi ích ensemble, không phải biểu diễn. Chi phí: feature/routing tăng
tuyến tính theo số head (4 head = 4× vector, 64 trọng số định tuyến/tia
ở 16 bin), phần gộp voxel không đổi.

**5. Lớp càng giống nhau, mọi decoder cùng sụp.** Prototype dùng chung
thành phần corr 0,8: rank-one tiền cảnh 0,643, depth-aware bị che 0,237,
multi-head cả tia 0,278 (corr 0: 0,807). Multi-head gỡ nút thắt *biểu
diễn theo độ sâu*, không gỡ nút thắt *phân biệt lớp*.


## v0.4.0 — Một flow, hai việc: khôi phục posterior từ simplex (One Flow-style)

One Flow, Two Tasks (arXiv:2612.28154, 17/12/2026) ghép mạng vận tốc
không nhận nhãn với nguồn Gaussian theo lớp có tâm tạo simplex đều.
Trừ dự đoán endpoint tối ưu khỏi ảnh cho trung bình hậu nghiệm của tâm
lớp `m = Σ p_k c_k`; với tâm simplex đã trừ trung tâm `c_k = s(e_k − 1/K)`
thì `m = s(p − 1/K)` và posterior khôi phục dạng đóng `p = m/s + 1/K` —
một lần đánh giá vận tốc, không ODE ngược, không head phân loại. Tác giả
báo MNIST 99,08%/FID 5,24, CIFAR-10 83,20%/FID 28,98. Repo này tách
riêng **ánh xạ khôi phục** để đo nó gãy ở đâu khi dự đoán endpoint không
hoàn hảo (s=1, posterior peaked top=0,5, nhãn rút từ chính posterior,
4.000 mẫu/ô):

**1. Argmax bền, posterior thì không.** Nhiễu endpoint σ=0,05: argmax
vẫn 1,000 nhưng L1 posterior đã 0,304 (K=10) và 0,903 (K=100) — nhiễu
trải trên K−1 tọa độ nhỏ cộng dồn. σ=0,2: argmax 0,719 (K=10) so 0,490
(K=100); σ=0,4: 0,364 so 0,119. Nhiều lớp không đổi độ khó argmax ở
nhiễu nhỏ nhưng giết posterior và argmax ở nhiễu vừa, vì lớp thắng phải
thắng max của K−1 nhiễu.

**2. Decoder: chiếu simplex thắng L1, thua NLL vì số 0.** σ=0,1: linear
L1 0,800/khối âm 0,196; clip 0,529; chiếu 0,512 nhưng NLL 3,915 (chiếu
đặt nhiều tọa độ đúng 0, nhãn thật rơi vào đó là phạt vô hạn). Trộn
ε=0,05 với đều: L1 0,491 **và** NLL 1,994 — thắng cả hai trục. Làm sắc
T=0,5 hại cả hai (0,649/4,192). Lượng tử hoá endpoint bước 0,25 vẫn
argmax 1,000, L1 0,367 — độ chính xác số học không phải nút thắt.

**3. Co endpoint (endpoint loss học thiếu) chỉ hại hiệu chuẩn.** `m̂=αm`
với mọi α>0 giữ nguyên argmax (định lý: thứ tự tọa độ không đổi), nhưng
α=0,5 kéo maxp 0,800→0,450, L1 0,700, NLL 0,864→1,170; α=1,5 chiếu thành
one-hot, NLL 4,084. Ngược lại kéo lệch về một lớp ưu ái (bias dọc tâm
lớp 0, posterior top=0,4): pull 0,2 argmax còn 0,826, pull 0,4 còn
0,101 — mất cân bằng endpoint loss giữa các lớp mới là thứ giết accuracy,
không phải co đều.

**4. Không gian môi trường pha loãng nhiễu đẳng hướng, không pha loãng
nhiễu thẳng hàng lớp.** Tổng norm lỗi cố định 0,6, K=10: nhiễu đẳng
hướng trong D=10/128/3072 cho argmax 0,756/1,000/1,000 (chỉ thành phần
trong không gian con K−1 chiều sống sót qua khôi phục); cùng norm đó
dồn vào không gian con lớp thì argmax kẹt 0,756 ở mọi D. Ảnh độ phân
giải cao chỉ bảo vệ nếu lỗi vận tốc thật sự đẳng hướng — lỗi có cấu
trúc theo lớp thì không.

**5. Simplex là hình học tối ưu, tâm ngẫu nhiên trả giá điều kiện hoá.**
cond(Gram) simplex = 1,00; tâm Gaussian ngẫu nhiên cùng norm ở
dim=10/20/50/200: cond 2.439/16,6/3,9/2,1, argmax ở σ=0,1 là
0,581/0,900/0,963/0,976 so simplex 0,987. Tâm thật trôi δ=0,03/tọa độ mà
khôi phục vẫn giả định simplex: argmax 1,000, L1 0,117 — trôi nhỏ vô
hại, hình học xấu từ đầu mới hại.

**6. Hình dạng posterior quyết định giá của nhiễu.** σ=0,15: peaked
top=0,9 argmax 1,000, top=0,5 còn 0,884, top=0,3 còn 0,451; Dirichlet
α=5 (maxp thật 0,178) argmax chỉ 0,208 nhưng maxp khôi phục 0,309 —
nhiễu **tạo** tự tin giả trên posterior phẳng. Độ chính xác phân loại
của cơ chế này bị chặn bởi khoảng cách top-1/top-2 của posterior thật,
không phải bởi ánh xạ khôi phục.

**7. Lớp lạ ngoài simplex: posterior mù, phần dư thấy.** Tâm lớp mới
đẩy khỏi bao affine một đoạn shift dọc hướng (1,…,1): posterior khôi
phục maxp 0,956 — tự tin hơn cả mẫu trong lớp (0,785) — ở mọi shift,
vì khôi phục tuyến tính bỏ qua thành phần trực giao. Norm phần dư tới
bao affine phát hiện ở 1% FPR: shift 0,02→0,068, 0,05→0,684, 0,10→1,000.
Muốn open-set phải đo phần dư, không nhìn posterior.


## v0.5.0 — Expert explosion và pha khử nhiễu (Phase-MoE-style)

Phase-MoE (arXiv:2612.27657, 16/12/2026): trong block diffusion LM, mỗi
token chỉ chọn vài expert nhưng cả block/batch kích hoạt gần hết pool —
trọng số phải stream HBM→SRAM nên decode nghẽn bộ nhớ. Tác giả giới hạn
pool expert theo pha khử nhiễu (số token còn mask) khi huấn luyện và gom
request cùng pha khi suy luận: Top-128 giảm 44,9% expert phân biệt, kernel
latency −31,8%, throughput +7,3% so FCFS. Repo mô phỏng router tổng hợp
(E=256 expert, k=8/token, 16 pha; điểm = độ phổ biến − ((pha−μ)/width)² +
bias nội dung + nhiễu token), đo expert phân biệt/batch và regret điểm
router so routing tự do — cái giá chất lượng mà huấn luyện dưới ràng buộc
phải mua lại.

**1. Vụ nổ là tổ hợp thuần.** Routing đều độc lập có dạng đóng
E·(1−((E−k)/E)^N): 32 token đã chạm 163/256 expert, 128 token 252/256.
Router tương quan theo pha làm chậm nhưng không chặn: cùng pha 32 token
chạm ~63, 512 token ~110; trộn pha (FCFS) 512 token chạm 243/256 (95%).
Mỗi token thưa không có nghĩa batch thưa.

**2. Cái chặn vụ nổ trong một block là tương quan, không phải k.** Giảm
nhiễu token σ 1,0→0,3: distinct 32 token 62,6→24,3. Thu hẹp width pha
3→1,5: 62,6→48,0. Bias nội dung chung của request càng mạnh càng gom
(content σ 0→1,5: 80,1→41,5). Mất hẳn tín hiệu pha (width→∞): 123,7 —
gấp đôi mặc định.

**3. Gom pha một mình đã ăn gần hết phần thưởng.** Batch 16 request × 32
token: FCFS distinct 241,4 (94% pool); gom theo pha 123,5 (**−48,8%**,
regret 0); gom pha + pool128 116,5 (−51,7%, regret ≈0); pool96 100,8
(−58,3%, regret 0,020); pool64 72,4 (−70,0%, regret 0,069); pool32 37,9
(−84,3%, regret 0,274). Ngược lại pool128 mà vẫn FCFS: 240,6 — **giới hạn
pool không gom pha thì vô dụng**, vì mỗi pha mang pool riêng của nó vào
batch. Thứ tự đúng: scheduler trước, ràng buộc router sau. (Số của tác
giả −44,9%/−56,2% cùng cỡ với mô phỏng này dù router tổng hợp.)

**4. Pool kề pha chồng lấn mạnh — đó là lý do gom pha chạy.** Pool128:
pha kề chồng 0,931, cách 2 pha 0,854, cách 8 pha 0,249 (ngẫu nhiên
0,500). Pool32: kề 0,754, cách 8 pha 0,000. Gom "pha gần" chứ không cần
"pha bằng nhau".

**5. Cửa sổ nhìn trước của scheduler: mean wait bảo toàn.** Hàng đợi quá
tải (24 đến/step, phục vụ batch 16/step): cửa sổ 16 (FCFS) distinct
242,9; cửa sổ 64 distinct 133,8; cửa sổ 128: 127,5 rồi bão hòa. Mean wait
giữ nguyên 10,00 step ở mọi cửa sổ (work-conserving, batch cố định —
cửa sổ chỉ phân phối lại thời gian chờ), max wait 20→24. Cái giá của gom
pha là đuôi chờ, không phải trung bình.

**6. Latency: đảo ngược số của tác giả.** Mô hình fixed + distinct·load +
token·k·compute: tỉ lệ load/compute 0,5→50 cho speedup gom-pha+pool128
1,015×→1,629×. −44,9% distinct mua −31,8% kernel latency hàm ý nạp trọng
số chiếm 0,708 kernel; cặp số Top-96 (−56,2%→−38,5%) hàm ý 0,685 — hai
ước lượng khớp nhau, kernel MoE của họ đúng là nghẽn nạp trọng số.

**7. Độ phổ biến lệch cũng chặn vụ nổ — miễn phí nhưng không đủ.** Tăng
σ phổ biến 0→2: FCFS distinct 253,0→120,6 ngay cả không gom pha (router
tự tập trung vào expert hot). Nhưng gom pha + pool128 vẫn thắng ở mọi
mức (122,8→67,0) và regret ~0: hai cơ chế cộng dồn chứ không thay nhau.


## v0.6.0 — Xác suất của decision model có dùng được không? (Nemotron Decision-style)

NVIDIA Nemotron 3.5 Decision 8B (model card, 15/12/2026) là model quyết
định không sinh văn bản: nhận state + câu hỏi + lựa chọn, trả xác suất từng
lựa chọn trong một forward. Hai layout attention: *accuracy* (mỗi câu đọc
lại state) và *throughput* (state mã hóa một lần dùng chung, state không
thấy câu hỏi nên dự đoán có thể đổi). Hãng báo tốc độ; xác suất trả về có
**hiệu chuẩn** đủ để abstain/định tuyến theo chi phí hay không là việc của
người dùng. Module này tách đúng câu hỏi đó: bài toán quyết định tổng hợp
có posterior thật đã biết (state tiềm ẩn 24 chiều, mỗi câu hỏi đọc 6 tọa độ,
nhãn rút từ softmax utility thật), router mock đọc riêng vs đọc chung qua
nút thắt hạng thấp + nhiễu state chung.

**1. Đọc chung rẻ theo Q, đắt theo hạng nút thắt.** Chi phí attention bậc
hai (state 4096 token, câu hỏi 128): Q=1 hai layout ngang nhau (tỉ lệ
0,971), Q=8 đọc chung còn 0,148 (6,76×), Q=64 còn 0,045 (22,2×) — trần là
Q khi state dài. Nhưng nén state xuống hạng 12/24 (kèm nhiễu mã hóa chung
σ=0,35) làm accuracy 0,602 → 0,439, ECE 0,012 → 0,116; hạng 24 vẫn mất
0,574 vì nhiễu chung. Layout throughput không miễn phí: nó đổi accuracy
lấy hệ số Q, và xác suất của nó lệch hiệu chuẩn hơn hẳn.

**2. Một nhiệt độ sửa gần hết lệch hiệu chuẩn — không đụng thứ hạng.**
Nhân điểm số với hệ số tự tin 0,4–5,0: accuracy đứng yên ~0,61, ECE phình
0,014 → 0,288 ở hệ số 5. Temperature scaling khớp trên tập validation
(nhiệt độ khớp ≈ đúng hệ số đã nhân: 4,85 cho hệ số 5) kéo ECE về
0,011–0,016 và Brier/NLL về mức gốc ở mọi hệ số. Hiệu chuẩn là bài toán
một tham số — miễn là độ lệch thật sự là một hệ số thang toàn cục.

**3. Ngưỡng abstain tối ưu theo chi phí đúng lý thuyết, nếu hiệu chuẩn.**
Dự đoán khi (1−p)·C_lỗi ≤ C_abstain, tức p ≥ 1 − C_abstain/C_lỗi. Trên dữ
liệu hiệu chuẩn, ngưỡng tối ưu thực nghiệm khớp lý thuyết trong ±0,03 ở
mọi tỉ lệ chi phí thử (0,53/0,50; 0,82/0,80; 0,89/0,90; 0,99/0,98). Nhưng
lệch hiệu chuẩn dời ngưỡng hiệu dụng trong im lặng: tự tin gấp 3 với
ngưỡng danh nghĩa 0,80 cho coverage 0,657 thay vì 0,184, selective accuracy
0,697 thay vì 0,892, chi phí kỳ vọng 0,267 thay vì 0,183 (+46%); thiếu tự
tin 0,5 thì coverage sụp còn 0,017. Temperature scaling trước khi đặt
ngưỡng khôi phục đúng cả ba số.

**4. Ngưỡng max-prob cố định sụp theo số lựa chọn K.** Ngưỡng 0,80:
coverage 0,510 ở K=2 → 0,192 (K=4) → 0,070 (K=8) → 0,011 (K=32), dù
selective accuracy vẫn ~0,84–0,90. Entropy chuẩn hóa theo log K giữ
coverage phẳng hơn (0,224 → 0,023) nhưng selective accuracy rơi ở K lớn
(0,734); margin 0,5 giữ coverage cao nhất mọi K nhưng selective accuracy
thấp nhất. Không tiêu chí nào chuyển nguyên vẹn qua K — ngưỡng phải khớp
lại theo K và theo chi phí, không copy từ bài toán ít lựa chọn.

**5. Lỗi tương quan chỉ cắn khi câu hỏi liên quan.** Câu hỏi độc lập về
cùng state: P(cả 8 sai) đọc chung hạng 12 là 0,0158 so 0,0110 khi nhiễu
độc lập cùng độ lớn — tương quan yếu vì mỗi câu đọc tọa độ khác nhau.
Câu hỏi liên quan (cùng focus/prototype, kiểu diễn đạt lại một quyết
định): P(cả 8 sai) **0,104** với nhiễu state chung so 0,059 nhiễu độc lập
(gấp 1,76), độ lệch chuẩn accuracy theo lô 0,295 so 0,272. Accuracy từng
câu không thấy rủi ro này; hỏi nhiều câu diễn đạt lại trên một lần mã hóa
state chung không phải là nhiều phiếu độc lập.

**6. Thiên vị vị trí: trung bình hoán vị sửa được, giá ×K.** Cộng bonus
cho lựa chọn đầu tiên: bias 1,0 làm lựa chọn 0 được chọn 45,6% (ngẫu nhiên
25%), accuracy 0,618 → 0,574, ECE 0,057; bias 2,0 accuracy còn 0,479.
Trung bình xác suất qua K vòng dịch cyclic khôi phục accuracy 0,618–0,619
ở mọi bias (ECE còn dư 0,029–0,087 vì trung bình xác suất tự nó làm mềm
phân phối) — đúng giá K lần forward mà layout throughput cố tránh, nên
chỉ đáng khi thiên vị vị trí đo được là thật.

## v0.7.0 — Cache quỹ đạo: khi nào phải đánh giá lại? (DARC-style)

DARC (arXiv:2612.29444, 17/12/2026) tăng tốc video world model ở biên
bằng cách bỏ qua lần đánh giá neural trên quỹ đạo lấy mẫu: mỗi lần đánh
giá thật vừa làm anchor dự đoán output, vừa cho defect (sai số dự đoán
trước khi gọi) để hiệu chuẩn độ tin cậy; phơi nhiễm tích lũy vượt
ngưỡng thì buộc tái neo. Tác giả báo tín hiệu định tuyến Spearman
ρ=0,95 với sai số tái sử dụng của chính phương pháp (cache trước
≤0,50), tăng tốc 2,4–3,0× và giảm 59–70% năng lượng trên Jetson AGX
Thor. Repo mô phỏng cơ chế trên trường ODE tổng hợp 8 chiều, 320 bước:
tâm chuyển động có pha chậm và đợt bùng tốc ×4 (25% quỹ đạo), chiến
lược cache cố định k bước vs tái neo thích ứng theo phơi nhiễm
(scale × độ dài đường đi từ anchor, scale hiệu chuẩn EMA từ defect),
24 seed/ô. Sai số tái sử dụng thật chỉ đo ngoại tuyến để phân tích —
đúng điểm mù mà DARC nêu: khi bỏ qua đánh giá thì không quan sát được.

**1. Tín hiệu tuổi bước là tín hiệu yếu — khớp tuyên bố của DARC.**
Spearman với sai số tái sử dụng thật: tuổi bước từ anchor ρ=0,416,
tốc độ trường hiện tại 0,524, khoảng cách latent từ anchor 0,821,
phơi nhiễm tích lũy 0,862, độ thay đổi dự đoán 0,881. Cache cố định
theo k về bản chất định tuyến bằng tín hiệu tệ nhất trong các tín hiệu
rẻ; hình học latent/predicted-change mang gần hết thông tin. Mô phỏng
chưa chạm 0,95 của DARC nhưng thứ hạng tín hiệu trùng khớp.

**2. Thích ứng thắng ở đuôi sai số, không thắng mọi metric.** Ở ngân
sách tương đương ~54–57 lần đánh giá: cố định k=6 sai số tái sử dụng
trung bình 1,264/tối đa 12,73, thích ứng τ=0,6 là 0,717/8,59; ở
~36–40 lần: k=8 là 2,361/19,46, thích ứng τ=1,6 là 1,574/10,96. Nhưng
độ lệch quỹ đạo tối đa chỉ thắng nhẹ (1,37 so 1,53; 2,47 so 2,88) và
sai số cuối nhiễu vì trường co rút tự tha thứ lỗi cũ — chất lượng cuối
là metric khoan dung nhất, đuôi sai số mỗi bước mới là nơi cache cố
định trả giá.

**3. Hiệu chuẩn từ defect là phần không thể bỏ.** Scale ban đầu sai
~400× (0,05): đóng băng scale thì chỉ đánh giá 14,8/320 bước, sai số
tái sử dụng 9,276, lệch tối đa 7,03; hiệu chuẩn EMA từ defect khôi
phục về 65,0 lần đánh giá, sai số 0,720 — gần điểm vận hành đúng.
Scale sai ngược (20): đóng băng thì không bao giờ bỏ qua được bước nào
(320/320, mất sạch speedup), hiệu chuẩn về 68,9 lần. Ngưỡng phơi nhiễm
không có ý nghĩa tuyệt đối; nó chỉ có nghĩa sau khi defect neo nó vào
thang sai số thật.

**4. Ngân sách tự điều chỉnh theo độ khó — và theo dịch chuyển chế
độ.** Cùng τ=0,35: trường không bùng tốc tốn 29,9 lần đánh giá, bùng
×2 tốn 46,0, ×4 tốn 67,8, ×8 tốn 103,3. Tốc độ trường nhân 3 từ giữa
quỹ đạo (ngưỡng chỉnh từ trước): cố định k=4 sai số tái sử dụng nổ
6,828 (tối đa 115,84, lệch 9,33), thích ứng tự chi thêm 121,5 so 67,8
lần đánh giá và giữ sai số 0,591. Cache cố định cam kết ngân sách
trước khi biết độ khó; tái neo cam kết sai số và để ngân sách trôi.

**5. Ngoại suy bậc cao không miễn phí.** Dự đoán giữ nguyên (bậc 0)
dưới điều khiển thích ứng tốn 149,6 lần đánh giá so 67,8 của ngoại suy
tuyến tính — defect lớn làm scale hiệu chuẩn phình và hệ tự đánh giá
dày hơn. Bậc hai giảm còn 52,7 lần nhưng sai số tái sử dụng tăng
0,543→0,772 và tối đa 8,06: ngoại suy cong qua đợt bùng tốc thì vượt
lố. Bậc một là điểm ngọt trong mô phỏng này.

**6. Trường đồng nhất: phí thích ứng gần như biến mất.** Không bùng
tốc, thích ứng τ=0,05 tốn 74,2 lần, lệch tối đa 0,016 so cố định k=4
80 lần/0,024 — vẫn thắng nhẹ nhờ giai đoạn chuyển tiếp đầu quỹ đạo.
Đảo ngược speedup DARC: 2,4× ở tỉ lệ đánh giá 0,30 hàm ý chi phí cố
định ≈16,7% tổng; 3,0× ở 0,25 hàm ý ≈11,1% — phần không bỏ qua được
(solver, scheduling, decode) vẫn là trần, như mọi cache.

## v0.8.0 — Ước lượng attention cụm bậc hai (RetroInferV2-style)

RetroInferV2 (arXiv:2612.25912, 16/12/2026) là sparse attention theo
cụm KV: token quan trọng truy xuất chính xác, cụm còn lại ước lượng
từ centroid; bản V2 thêm hiệu chỉnh Taylor bậc hai bằng phương sai
đường chéo của cụm, không lấy thêm token nào. Tác giả báo khoảng
cách accuracy tới full attention hẹp hơn 30% trên RULER và 80% trên
LongBench, latency attention giảm tối đa 81,7% (kernel hợp nhất),
throughput đỉnh +67% so RetroInfer gốc. Repo mô phỏng cơ chế trên
cụm key tổng hợp: đại lượng một cụm đóng góp là Σexp(q·kᵢ), ước
lượng bậc nhất n·exp(q·μ), bậc hai nhân thêm exp(½Σqⱼ²Varⱼ), đối
chiếu exact, 30 seed/ô trừ khi ghi khác.

**1. Bậc nhất luôn thiếu, và thiếu đúng ½ phương sai hình chiếu.**
Log(ước lượng/exact) bậc nhất: σ=0,25 là −0,031, σ=1 là −0,490,
σ=2 là −1,935 — khớp −½σ²|q|² (Jensen). Bậc hai đưa về +0,001 /
+0,010 / +0,064 trên key Gaussian độc lập: hiệu chỉnh gần như xóa
sạch bias, cái còn lại là nhiễu mẫu (sd 0,003 → 0,342 theo σ) và
một bias dương nhỏ vì log của trung bình khác trung bình của log.
Nhiệt độ query và độ trải cụm là cùng một núm: |q| gấp đôi tương
đương σ gấp đôi, mọi số liệu trùng nhau từng chữ số.

**2. Phương sai đường chéo mù trước tương quan dọc hướng query.**
Key equicorrelated ρ, q thẳng hàng nhân tố chung, σ=0,3: bậc nhất
−0,045 (ρ=0) → −1,259 (ρ=0,9); hiệu chỉnh đường chéo chỉ kéo được
tới −1,216 vì nó nhìn thấy σ²=0,09 trong khi phương sai hình chiếu
thật là σ²(1+ρ(d−1))≈2,52. Hiệu chỉnh hiệp phương sai đầy đủ
qᵀΣq về đúng ~0,000 mọi ρ — nhưng tốn d² số/cụm thay 2d. Cụm KV
thật mà có hướng trội thẳng hàng query thì bậc hai đường chéo gần
như không cứu được gì; nó chỉ đúng khi cụm gần đẳng hướng theo
hướng q.

**3. Hình dạng cụm quyết định dấu sai số còn lại.** Cùng phương
sai, q tập trung một tọa độ, σ=1,5: Gaussian bậc hai +0,000,
hai điểm (đa mode) **+0,267** và uniform +0,182 — phân phối bị
chặn thì cosh(a) < exp(a²/2) nên hiệu chỉnh vượt lố; lệch phải
(exponential đã tâm hóa) **−2,203** — đuôi nặng làm vài token cực
trị chi phối tổng mà moment bậc hai không thấy. Nhưng q trải đều
32 tọa độ thì CLT xóa gần hết khác biệt hình dạng (hai điểm còn
+0,042, lệch còn −0,078): hiệu chỉnh Taylor sống nhờ hình chiếu
q·δ gần Gaussian, và điều đó đúng khi q không tập trung.

**4. Cụm lớn tự trung bình, cụm nhỏ thì nhiễu chi phối.** σ=1,5:
sd log-ratio bậc hai n=16 là 0,387, n=64 là 0,209, n=256 là 0,141,
n=1024 là 0,062, mean dương +0,02–0,05 mọi n. Gộp cụm để giảm chi
phí tóm tắt thì σ cụm tăng (bias bậc nhất tệ đi) nhưng ước lượng
bậc hai ổn định hơn — hai lực ngược nhau, điểm ngọt nằm ở cụm đủ
lớn để tự trung bình nhưng đủ chặt để hình chiếu còn nhỏ.

**5. Sửa mẫu số mà không sửa tử số là sửa nửa vời.** Value tương
quan với độ lệch key (value_corr): lỗi đầu ra attention khi chỉ
hiệu chỉnh điểm số rồi nhân value trung bình là 0,059 / 0,175 /
0,354 / 0,711 ở value_corr 0/1/2/4; thêm số hạng hiệp phương sai
value–key Cov(v, q·δ) kéo xuống 0,031 / 0,035 / 0,040 / 0,059.
Token được chú ý nhiều mà value cũng lệch hệ thống thì centroid
value là ước lượng sai có hệ thống, không phải nhiễu.

**6. Bậc hai thắng cả ở xếp hạng truy xuất.** 64 cụm × 128 token,
độ trải trộn, fetch cụm điểm cao nhất: fetch 0% lỗi đầu ra bậc
nhất 0,0359 / bậc hai 0,0349 nhưng log sai số điểm tổng −0,581 so
−0,005; fetch 12,5% lỗi 0,0270 so 0,0166; fetch 25% là 0,0172 so
0,0100; fetch 50% là 0,0116 so 0,0049. Bậc nhất đánh giá thấp hệ
thống cụm trải rộng nên xếp hạng truy xuất của nó bỏ sót đúng cụm
cần fetch; bậc hai sửa cả thứ hạng lẫn phần còn lại. Chi phí tóm
tắt gần như miễn phí (centroid + phương sai đường chéo = 0,8% KV
đầy đủ ở 8.192 token/d=128/64 cụm), fetch mới là chi phí thật.
Đảo ngược con số tác giả: latency giảm 81,7% = nhanh 5,46×; nếu
fetch 5/10/15% token thì phần chi phí cố định hàm ý là 14,0% /
9,2% / 3,9% — trần Amdahl nằm ở phần không bỏ qua được, như mọi
sparse attention.

## v0.9.0 — Tìm kiếm theo giai đoạn và đáp án mốc (Inference Scaling-style)

Inference Scaling (arXiv:2612.27736, 17/12/2026) tổ chức sinh theo
giai đoạn: mỗi giai đoạn mở rộng tiền tố ứng viên song song, hoàn
thiện thử (base completion) để chấm và cắt nhánh yếu giữa chừng, và
giữ lại một đáp án hoàn chỉnh đã chấm làm mốc chống trôi đa giai
đoạn — chỉ dùng điểm toàn đáp án (verifier/reward/tín hiệu nội tại),
không huấn luyện. Tác giả báo hơn Best-of-N/Beam Search/Suffix MH
trên 7 benchmark toán/code/khoa học với model mở 1,5B–35B, +tối đa
18,3 điểm phần trăm toán thi đấu chỉ bằng tín hiệu nội tại. Repo mô
phỏng cơ chế trên cây suy luận tổng hợp có ground truth: đáp án là
đường qua 4 segment, mỗi tiền tố có chất lượng ẩn q (tương quan
cha–con 0,7), đáp án hoàn chỉnh đúng với xác suất sigmoid(1,6y−0,8)
(accuracy một đáp án 0,366), điểm reward quan sát được là y + nhiễu
σ=0,5; hoàn thiện từ tiền tố giai đoạn s cho y tương quan √(s/4) với
q. Ngân sách tính bằng segment đã sinh, 2.000 bài/ô.

**1. Staged thắng Best-of-N ở mọi ngân sách, nhưng beam thắng staged
khi tín hiệu tiền tố rẻ và đáng tin.** Ngân sách ~64 segment:
Best-of-N-16 là 0,805, staged 4×2 (rộng 4, 2 base completion/tiền
tố) là **0,852**, beam 4×4 xếp hạng bằng tín hiệu nội tại tương quan
0,7 với chất lượng thật là **0,884** ở chỉ 52 segment — tín hiệu rẻ
không tốn segment hoàn thiện nên beam mua được nhiều nhánh hơn.
Nhưng lợi thế đó mong manh theo độ thẳng hàng của tín hiệu: tương
quan 1,0/0,7/0,4/0,0/−0,4 cho beam 0,922/0,884/0,842/0,765/**0,624**
— điểm giao với staged nằm quanh tương quan ~0,45, và tiền tố đánh
lừa (trông hay, kết dở, tương quan âm) kéo beam xuống dưới cả
Best-of-N, trong khi staged không đổi vì nó chỉ tin điểm toàn đáp
án. Đó đúng là tuyên bố của paper: whole-response score là tín hiệu
duy nhất không cần giả định tiền tố trông-hay-thì-tốt.

**2. Đáp án mốc là nửa giá trị của thuật toán, và giá trị tăng theo
số giai đoạn.** Bỏ mốc (chỉ lấy đáp án tốt nhất của giai đoạn cuối):
4 giai đoạn accuracy 0,852 → **0,747**; 8 giai đoạn 0,804 →
**0,583**, tệ hơn cả Best-of-N cùng ngân sách (0,757) — cắt tỉa giữa
chừng mà không giữ mốc là trôi đa giai đoạn đúng nghĩa: mỗi lần cắt
sai 45% số giai đoạn (p-regret trung bình 0,052/giai đoạn) và lỗi
cộng dồn. Mốc được trả về thật trong 64% bài ở 4 giai đoạn, 85% ở
8 giai đoạn. Ở 1 giai đoạn staged thoái hóa thành Best-of-N
(0,806 so 0,802) — không có giai đoạn thì không có gì để giữ.

**3. Rộng thắng sâu: base completion là chi phí, không phải miễn
phí.** Chấm tiền tố ăn 60–92% ngân sách staged (cấu hình 4×2: 75%).
Quanh 60 segment: rộng 6×1 completion là 0,849, 4×2 là 0,852, 3×3
là **0,860**, 2×4 là 0,812 — tăng completion/tiền tố cắt p-regret
từ 0,089 xuống 0,017 (cắt tỉa chính xác hơn hẳn) nhưng accuracy
vẫn rơi vì ngân sách bị ăn hết vào chấm điểm, còn ít nhánh để khám
phá và ít đáp án hoàn chỉnh trong hồ mốc. Điểm ngọt nằm ở 2–3
completion/tiền tố; chấm kỹ hơn là tự hại ở ngân sách cố định.

**4. Nhiễu reward và độ bền tiền tố đặt trần cho mọi chiến lược.**
Nhiễu điểm toàn đáp án σ=0/0,5/1/2: staged 0,899/0,852/0,748/0,622,
Best-of-N 0,860/0,805/0,712/0,568 — khoảng cách staged–BoN giữ
nguyên ~+0,04–0,05 mọi mức nhiễu (cơ chế không phụ thuộc chất lượng
verifier, chỉ trần tuyệt đối phụ thuộc). Beam bền nhiễu nhất
(0,742 ở σ=2) vì phần lớn xếp hạng của nó không đi qua reward.
Độ bền cha–con ρ=0/0,4/0,7/0,95: staged 0,832/0,852/0,852/0,793,
beam 0,822/0,865/0,884/0,779, Best-of-N đứng yên ~0,805 (kiểm chứng
mô hình) — tiền tố quá bền thì các nhánh con gần như giống nhau,
cắt tỉa thành chọn nhiễu (prune-error 0,40 → 0,56) và mọi tìm kiếm
theo giai đoạn mất đất. Trần xếp hạng tiền tố hoàn hảo (oracle giá
trị thật) là 0,917 cho beam 4×4: tín hiệu nội tại tương quan 0,7 đã
lấy 0,884, phần còn lại không mua được bằng tín hiệu tốt hơn mà
phải mua bằng ngân sách.

## v0.10.0 — Nén KV theo năng lượng query (DEFECT-style)

DEFECT (arXiv:2612.22714, 14/12/2026) lấy mỗi cặp tọa độ pre-RoPE làm
đơn vị học codebook/phân bổ độ chính xác/lưu trữ, trọng số hóa lỗi tái
tạo theo năng lượng query khi hiệu chuẩn ngoại tuyến, và dùng bộ giải
toàn cục gán độ chính xác hỗn hợp theo ngân sách cache khóa. Tác giả
báo 2,13 bits/phần tử (BPE) cạnh tranh baseline 2,41–4,61 BPE, cache
KV giảm 7,33× so BF16, speedup tối đa 1,59× trên A800 batch lớn. Repo
mô phỏng lõi rate–distortion trên cặp tổng hợp: mỗi cặp có hiệp phương
sai khóa Σ (độ trải, dị hướng, hướng) và moment bậc hai query W (năng
lượng, dị hướng, hướng); lỗi logit attention của cặp là
E[(q·δ)²] = trace(W·E[δδᵀ]). Đường cong giải tích tốc độ cao
D(b) = A·2^-b (b = bit/cặp) cộng codebook Lloyd thật huấn luyện trên
khóa lấy mẫu, neo ngân sách 2,13 BPE = 4,26 bit/cặp, 64 cặp, 20 seed/ô.

**1. Giá trị của hiệu chuẩn query là độ lệch giữa các cặp, và nó nhân
lên chứ không cộng.** Ở 4,26 bit/cặp, tỉ lệ méo so phân bổ đầy đủ
(water-filling theo hằng số thật √(det W·det Σ)): không lệch (mọi cặp
giống nhau) uniform/key-only/query-only đều ≈1,00 — không có gì để
phân bổ. Lệch lognormal σ=0,5 cả hai phía: uniform 1,30, key-only
1,14, query-only 1,13. σ=1,0: uniform **2,79**, key-only 1,69,
query-only 1,64. σ=1,5: uniform **9,46**, key-only 3,11. Lệch một
phía phơi bày điểm mù của heuristic: chỉ khóa lệch (σ khóa 1, query
0) key-only đạt 1,004 còn query-only 1,64 ngang uniform; chỉ query
lệch thì ngược lại (key-only 1,69 = uniform, query-only 1,000).
Heuristic theo phương sai khóa — cách làm phổ biến mà DEFECT phê
phán — mù hoàn toàn trước nửa còn lại của bài toán. Tỉ lệ gần như
không đổi theo BPE (uniform/full 2,61 ở 1 BPE → 2,80 ở 3–4 BPE): phân
bổ tốt tương đương mua thêm ~1,5 bit/cặp ở mọi ngân sách.

**2. Cặp là đơn vị đúng khi dị hướng cao; căn chỉnh trục quyết định
phần còn lại.** Lượng tử vô hướng từng chiều (chia bit tối ưu giữa hai
tọa độ) so VQ cặp: dị hướng 1 (đẳng hướng) tỉ lệ hằng số 1,01; dị
hướng 4 là 1,30; dị hướng 16 là **2,79** — tương quan trong cặp RoPE
là thứ lượng tử từng chiều không thấy. Codebook không trọng số (tối
thiểu MSE khóa) so codebook trọng số query: dị hướng 16, trục query
thẳng trục khóa 3,24× tệ hơn, ngẫu nhiên 2,84×, nhưng trục query
chéo trục khóa chỉ 0,996 — khi query nhìn vào hướng khóa yếu, lỗi
codebook thường dồn vào hướng khóa mạnh mà query không đọc nên gần
như miễn phí. Với VQ trọng số đầy đủ, hằng số √(det W·det Σ) không
phụ thuộc căn chỉnh chút nào (định lý, kiểm chứng trong test): hiệu
chuẩn query xóa hẳn biến số hướng.

**3. Codebook thật: trọng số query thắng ~2× từng cặp, nhưng đầu-cuối
phân bổ mới là đòn bẩy lớn.** Lloyd trên một cặp dị hướng (var khóa
8/0,5, năng lượng query 10 dị hướng 16, lệch trục): lỗi trọng số ở
2/4/6 bit/cặp là 5,66/2,01/0,61 không trọng số so **3,22/0,98/0,29**
có trọng số (1,76–2,11×); mỗi 2 bit thêm giảm lỗi ~3,3× thay vì 4×
lý tưởng tốc độ cao. Nhưng đầu-cuối (16 cặp, 128 token, ~2,13 BPE,
codebook thật): uniform+không trọng số logit RMSE 0,538/KL softmax
0,175; uniform+có trọng số 0,558/0,166 (không thắng rõ); phân bổ DP
toàn cục + có trọng số **0,402/0,085**, DP + không trọng số
0,398/0,085 — phân bổ cắt KL một nửa, còn metric codebook gần như
không phân biệt được ở quy mô này vì cặp quan trọng đã được cấp đủ
bit để lỗi của chúng nhỏ. Thứ tự ưu tiên khi triển khai: bộ giải phân
bổ trước, codebook trọng số sau.

**4. Bộ giải toàn cục gần như miễn phí; làm tròn water-filling thì
không.** Phân bổ nguyên so optimum liên tục: DP và greedy biên lợi
ích trùng nhau tới 3 chữ số ở mọi BPE (1,019–1,021 — chi phí nguyên
hóa ~2%), trong khi làm tròn water-filling rồi sửa drift là
1,046/1,027/**1,123** ở BPE 1/2,13/4. Ở 1 BPE, DP cho 17/64 cặp về
0 bit (bỏ hẳn cặp ít năng lượng) — mixed precision cực đoan là tối ưu
ở ngân sách thấp, không phải lỗi. Hiệu chuẩn cũ đi: năng lượng query
thật lệch lognormal σ so lúc hiệu chuẩn, phân bổ cũ/oracle là
1,03/1,12/1,58/2,76 ở σ=0,25/0,5/1,0/1,5 — vẫn thắng key-only
(1,74/1,90/2,70/4,89) và uniform ở mọi mức, nên hiệu chuẩn query
không cần tươi, chỉ cần đúng thứ hạng độ lớn.

**5. Overhead codebook chỉ biến mất ở ngữ cảnh dài — và số 7,33× tự
khai điều đó.** Codebook riêng từng cặp/head (phân bổ DP 2,13 BPE
nhãn, 32 cặp/head): BPE hiệu dụng ở ngữ cảnh 128/512/2.048/8.192/
32.768 là **7,63/3,50/2,47/2,21/2,15** — dưới ~8k token, codebook ăn
hết lợi ích nén (chỉ còn giảm 2,10× ở 128 token). Đảo ngược số liệu
DEFECT: 2,13 BPE nhãn thuần túy sẽ giảm 16/2,13 = 7,51×, tác giả báo
7,33× nên overhead hàm ý chỉ **0,053 BPE** — khớp ngữ cảnh dài hàng
chục nghìn token hoặc codebook dùng chung giữa các head/lớp; ở ngữ
cảnh ngắn con số đó không thể đúng với codebook riêng từng cặp.

## v0.11.0 — Đúng output hiện tại, sai khối lượng lịch sử (AOD-style)

AOD (arXiv:2612.27765, 17/12/2026) chỉ ra nén KV có thể giữ đúng output
attention hiện tại nhưng sai partition mass lịch sử (mẫu số softmax) —
lỗi chỉ lộ khi append token mới, vì khối lượng token mới chính xác bị
trộn với lịch sử đã lệch thang. Phân bổ mixed-precision theo méo quan
sát được trong tương lai thay vì lỗi output hiện tại giảm KL next-token
held-out ~10–12% cùng trần lưu trữ (Qwen2.5-7B/Llama-3.1-8B), block lịch
sử nén độc lập không tích lũy lỗi chéo block. Mô phỏng ở đây: 32 block
lịch sử tổng hợp (khối lượng, centroid value, độ nhạy log-mass), nén b
bit làm lệch khối lượng nhân tính exp(δ), δ sd tỉ lệ 2^(−b/2); block có
centroid gần trung bình output (mean-like) gần như vô hình với lỗi hiện
tại nhưng lộ nguyên khi append. Phân bổ uniform/lỗi-hiện-tại/AOD
(hiện tại + λ·partition)/partition-only/oracle biết trước share append,
ngân sách 64 bit, sàn 1 bit/block, 16 seed × 250 trial/ô.

**1. Lệch thang chung vô hình tuyệt đối — cho tới khi append.** Lịch sử
bị nhân thang c: lỗi output hiện tại đúng bằng 0 với mọi c (định lý),
nhưng c=1,2, lever append 1,5: lỗi 0,023/0,055/0,068/0,046 ở share
append 0,1/0,3/0,5/0,8 — cực đại quanh share 0,5, khi khối lượng mới và
cũ comparable; share quá lớn thì lịch sử bị pha loãng nên lỗi lại giảm.

**2. AOD là đánh đổi, không phải thắng miễn phí.** Mean-like 40%, share
0,8: AOD (λ=1) future MSE 0,00033 so phân bổ lỗi-hiện-tại 0,00038
(−12%) nhưng current MSE tệ hơn 0,00375 so 0,00364 (+3%); share 0,3 AOD
còn thua nhẹ cả tương lai (0,00205 so 0,00203) vì λ=1 quá tay cho share
thấp; share 0,5 AOD 0,00132 ngang oracle biết trước share. λ quét ở
share 0,3: λ=0 tốt nhất, λ=30 future tệ +35% — trọng số partition phải
theo share/lever kỳ vọng, không cố định.

**3. Lợi ích sống nhờ block mean-like.** Share 0,8, tỉ lệ future
AOD/current theo tỉ lệ mean-like 0/0,2/0,4/0,6/0,8:
0,988/0,925/0,882/0,729/0,721, trong khi current tệ dần
1,000/1,008/1,028/1,059/1,111. Không có block vô hình thì AOD không có
gì để sửa; càng nhiều khối lượng nằm ở block centroid-gần-trung-bình,
phân bổ lỗi-hiện-tại càng bỏ đói đúng chỗ sẽ lộ khi append.

**4. Lever append quyết định dấu.** Share 0,3, future MSE AOD/current:
lever 0 → 1,046 (AOD thua), lever 1,5 → 1,010, lever 3,0 → 0,940. Token
append càng khác lịch sử, sai partition mass càng đắt; append cùng phân
phối value với lịch sử thì méo AOD gần như không tồn tại.

**5. Partition-only là cực đoan sai; độc lập block là thật nhưng mong
manh.** Phân bổ chỉ theo partition cho log-partition var thấp nhất
0,0015 (AOD 0,0020, current 0,0027) nhưng future MSE tệ nhất trong ba
chiến lược ở mọi share — khối lượng đúng không thay được value đúng.
Lỗi block độc lập tự triệt: log-partition var n=8/32/128 block là
0,0179/0,0051/0,0031; nhưng tương quan codebook dùng chung ρ=1 giữ
0,067/0,053/0,052 không giảm theo n — tuyên bố "không tích lũy lỗi chéo
block" của AOD đúng đúng khi lỗi thật sự độc lập, và sụp nếu codebook
chung gieo bias cùng dấu. Ngân sách bằng sàn (32 bit) mọi chiến lược
giống hệt nhau (future 0,0215); lợi thế AOD ở share 0,5 giữ ~5% từ
48–128 bit. Đảo ngược KL giảm 10–12%: hàm ý ~20–24% méo nằm ở thành
phần partition vô hình với phân bổ hiện tại (mô hình hai thành phần,
gain tái phân bổ một bit) — khớp chế độ mean-like/share cao ở trên,
không phải mọi workload.


## v0.12.0 — Niêm phong block mới thấy offset (SealKV-style)

SealKV (arXiv:2612.02036, 01/12/2026) chỉ mã hóa KV theo block đã đủ
token (sealed block): niêm phong tách trellis encoding khỏi token mới
nhất và lộ ra offset theo kênh dùng chung giữa token lân cận mà rotation
không xóa được — trừ offset nâng cả 3 quantizer cũ tới +32 điểm retrieval
GPT-OSS-120B; gần lossless từ 3 bit không hiệu chuẩn, 2 bit giảm KV
6,6× mất 0,37 điểm Qwen3-14B, trellis ngắn hơn vẫn đủ tốt khi chạy
online. Mô phỏng ở đây: luồng key tổng hợp 256 token × 16 kênh, offset
theo kênh trôi chậm (random walk) + phần dư lệch thang lognormal;
quantizer scalar uniform/Lloyd-Max/rotation Hadamard/trellis 2D Viterbi
(rate đúng tuyệt đối: 1 bit branch + chỉ số trong subset) × xử lý offset
không/causal running-mean/sealed block-mean/oracle, NMSE = MSE/phương sai
phần dư, 6 seed/ô, scale từng kênh coi như đã lưu sẵn.

**1. Offset là toàn bộ câu chuyện; rotation không trừ được nó.** 2-bit
NMSE scalar 0,335 (không trừ) → 0,199 (causal) → 0,187 (sealed) → 0,191
(oracle: sealed còn thắng oracle vì block-mean hấp thụ luôn trung bình
phần dư của block, và nó được lưu nên hợp lệ). Rotation không trừ offset
tệ nhất mọi quantizer (0,523) và nổ theo độ mạnh offset: offset
0/1/2/4 cho rotation-none 0,179/0,247/0,523/2,234 trong khi scalar-sealed
đứng yên 0,187 — năng lượng offset được rotation bảo toàn nguyên vẹn
(định lý Parseval), chỉ bị trải đều ra mọi tọa độ rồi clip. Việc thật của
rotation là cân thang kênh: lệch thang lognormal σ=0,5 rotation-sealed
0,147 thắng scalar 0,185, nhưng σ=1,5 rotation sụp 0,406 (kênh áp đảo
nuốt mọi tọa độ sau trộn) trong khi scalar/trellis đứng yên ~0,13–0,19
nhờ scale từng kênh.

**2. Trellis ngây thơ đúng rate không thắng Lloyd.** Phần dư Gaussian
sạch 2-bit: scalar uniform NMSE 0,187, trellis 2D đầy đủ 0,130, Lloyd-Max
hiệu chuẩn 0,116 — trellis thắng uniform không hiệu chuẩn 30% nhưng thua
codebook hiệu chuẩn; gain trellis thật cần codebook tối ưu chung
(shaping/entropy), không chỉ ràng buộc dãy. Trên luồng có offset+sealed:
trellis 0,126 so Lloyd 0,113, scalar 0,187.

**3. Trellis ngắn "thắng" là rò rate.** Cửa sổ trellis (reset state mỗi
W cặp) NMSE: W=1 → 0,069, W=4 → 0,102, W=64 → 0,127, đầy đủ → 0,130.
Nhưng reset state cho chọn tự do subset đầu block: rate hiệu dụng
2 + 1/W bit — W=1 thực chất là quantizer 3-bit đội lốt 2-bit. Tuyên bố
"trellis ngắn ít mất chất" chỉ kiểm chứng được khi tính cả bit state
đầu; ở rate hiệu dụng bằng nhau, cửa sổ ngắn không còn lợi thế rõ.

**4. Block càng nhỏ càng tốt cho MSE, càng đắt overhead.** Drift 0,02:
block 8/32/64/256 NMSE 0,163/0,184/0,187/0,191 nhưng bit hiệu dụng
4,00/2,50/2,25/2,06 (offset 16-bit/kênh/block). Drift mạnh 0,15 phạt
block lớn rõ: 256 → 0,240. Causal thua sealed 6,5–14,7% (block 128→16):
đó là giá của việc không được nhìn tương lai trong block. Đảo ngược số
công bố: giảm 6,6× ở 2-bit hàm ý 2,424 bit hiệu dụng, ngân sách overhead
0,424 bit/phần tử → block ≥ 38 token nếu offset lưu 16-bit/kênh; block
64 cho 7,11×, block 32 chỉ 6,40× — con số 6,6× nằm đúng giữa, khớp
block vài chục token.

**5. Retrieval: trừ offset cứu scalar, rotation cứu lệch thang.** Needle
2-bit, 32 kênh: lệch thang 0,5 exact 0,910, scalar-none 0,585 →
scalar-sealed 0,860, rotation-sealed 0,945 (vượt exact nhờ co rút nhiễu
phần dư); lệch thang 1,0 exact sụp 0,170 (vài kênh áp đảo chi phối dot
product) nhưng rotation-sealed giữ 0,540, scalar-sealed 0,265. Thứ hạng
retrieval không suy ra được từ NMSE: trellis NMSE tốt hơn scalar nhưng
retrieval lệch thang 1,0 chỉ 0,190.


## v0.13.0 — Patch trên mặt cầu: cực không cần nhiều token (PanoViT-style)

PanoViT (arXiv:2612.27824, 17/12/2026) chỉ ra tangent patch đặt trên
lưới equirectangular cũ giữ nguyên vị trí/stride nên gần cực bị lấy mẫu
thừa nghiêm trọng; điều chỉnh cách lấy mẫu tangent giảm overlap
81,5% → 1,3%, số patch −36,1%, cộng 3D RoPE theo hình học cầu liên tục.
Mô phỏng ở đây thuần hình học: 12.000 điểm Fibonacci diện tích bằng
nhau trên mặt cầu đơn vị, ba layout cùng độ phân giải danh nghĩa
(rows=16, nửa góc patch 5,625°) — chữ nhật equirectangular, vuông
tangent trên tâm lưới cũ (legacy), vuông tangent với số patch mỗi hàng
tỉ lệ cos(vĩ độ) (adjusted) — đếm coverage, diện tích khối đặc dạng
đóng, méo hình, và mã vị trí 2D (lon/lat) so 3D (xyz).

**1. Legacy thừa mẫu toàn cầu 36%, nhưng ở cực là 87%.** Coverage trung
bình legacy 1,566 (giới hạn dạng đóng π/2 khi rows tăng: 1,549/1,566/
1,569 ở rows 8/16/32) nên tỉ lệ diện tích lấy mẫu lại là 0,361, max
coverage 16 tại cực. Theo băng vĩ độ: 0–30° là 1,045, 30–60° là 1,432,
60–75° là 2,643, 75–90° là **7,495** (thừa 86,7%). Vùng |lat|>60° chỉ
chiếm 13,4% diện tích cầu nhưng giữ 37,5% tâm patch legacy.

**2. Hàng cos(vĩ độ) tái lập gần đúng hai số của tác giả.** Adjusted:
512 → 328 patch (−35,9%, tác giả −36,1%), coverage trung bình 1,003,
thừa 0,027 ở rows=16 và **0,014 ở rows=32** (tác giả 1,3%), max
coverage 3. Cặp attention còn 0,408 lần theo bình phương tỉ lệ patch.
Nhưng đổi lại có lỗ: chỉ phủ 97,55% mặt cầu ở rows=16 (98,58% ở
rows=32) vì làm tròn số patch/hàng và biên hàng không khớp; phóng patch
×1,1 phủ 99,64% nhưng thừa nhảy 0,178, thu ×0,9 thừa 0,006 nhưng phủ
chỉ 80,79%. Không có điểm nào vừa phủ kín vừa thừa ~1% ở độ phân giải
này bằng patch vuông đều — overlap thấp và coverage kín là hai mục
tiêu căng nhau. Hàng equal-area (đều theo sin vĩ độ) còn tệ hơn:
402 patch, thừa 0,250, phủ 92,14%.

**3. Equirectangular phủ kín tuyệt đối nhưng méo theo cos.** Chữ nhật
lon/lat tile mặt cầu đúng coverage 1,000, thừa 0 — cái giá là diện
tích patch tỉ lệ cos(vĩ độ): ở 60° còn 0,500, 75° còn 0,259, 85° còn
0,087, kéo giãn ngang 2,0×/3,86×/11,47×, hệ số biến thiên diện tích
patch 0,479. Tangent patch mọi patch bằng diện tích (CV=0) và méo
gnomonic ở góc patch rows=16 chỉ 1,0194× — hình học tangent gần như
miễn phí, vấn đề duy nhất là đặt tâm ở đâu.

**4. Mã vị trí 2D nhảy ở seam và cực, 3D thì không — trừ khi tần số
nguyên.** Bước 0,01 rad, tần số hình học kiểu RoPE: khoảng cách mã 2D
ở xích đạo 0,0298 nhưng qua seam lon=±π là 0,5245 và qua cực 0,4893
(gấp ~17×); mã 3D đều 0,0243 ở cả ba nơi. Tần số nguyên sửa được seam
(0,0413, bằng bước xích đạo vì sin/cos(f·lon) tuần hoàn 2π) nhưng
không sửa được cực (0,4472): hai điểm sát nhau qua cực có lon lệch π
bất kể tần số. Đây là phần 3D RoPE mua được mà chỉnh tần số 2D không
mua được.

**5. Đảo ngược số công bố: 81,5% không phải thừa toàn cầu.** Nếu
"overlap" là tỉ lệ diện tích thừa toàn cầu ở diện tích patch cố định,
81,5% → 1,3% hàm ý coverage trung bình 5,405 → 1,013, và cùng với
patch chỉ giảm 36,1% thì diện tích mỗi patch phải giảm còn 0,293 lần.
Mô hình hàng cos ở đây khớp −36,1% patch và ~1,3% thừa phía adjusted,
nhưng legacy toàn cầu chỉ thừa 36,1% — con số 81,5% khớp hơn với vùng
cực (86,7% ở băng 75–90°) hoặc một định nghĩa overlap khác (theo patch,
theo cặp kề). Đọc số overlap phải hỏi: thừa trên vùng nào, trọng số
theo diện tích hay theo patch.

## v0.14.0 — Sửa serial chỉ trên shortlist: đuôi tiền tính giữ nguyên phân phối (DSpruce-style)

DSpruce (arXiv:2612.25909, 16/12/2026) gắn một recurrent head nhỏ vào
parallel block drafter, chỉ cập nhật điểm top-M ứng viên theo token trước,
phần còn lại giữ nguyên nên max + tổng chuẩn hóa của đuôi tiền tính một
lần song song — phân phối toàn vocabulary được giữ ở chi phí mỗi bước
không phụ thuộc cỡ vocab. Tác giả báo mean acceptance length >12 token
tại N=256, tăng tốc tới 11,4× Transformers. Module
`tile_delta/shortlist_correction.py` tách cơ chế đó trên logits tổng hợp
(hồ sơ hạng Zipf + nhiễu; `spread` là núm độ sắc — phân phối draft thật
thường sắc hơn nhiều mức spread=1 ở đây, nên đọc xu hướng theo spread
chứ không đọc một con số tuyệt đối).

**1. Đúng tuyệt đối, không phải xấp xỉ.** Shortlist sửa + đuôi tiền tính
khớp softmax toàn vocab tới max|Δp| = 5,6e-17 ở V=1.000–128.000, M=8–32.
Đây là đẳng thức đại số: mẫu số tách thành phần sửa được + phần hằng số.
Cái giá không nằm ở độ chính xác của phân phối — nó nằm ở hai chỗ khác
(mục 3 và 5).

**2. Phương án bị paper loại bỏ tệ đúng bằng khối lượng đuôi.** Renormalize
trong shortlist (vứt đuôi) có TV đúng bằng tail mass và KL = ∞ (giết token
đuôi mà phân phối thật vẫn giữ). Ở spread=1,0/M=32: TV 0,624, xác suất
token đầu bị thổi phồng ×2,67; spread=1,3/M=128: TV 0,163, thổi ×1,20;
spread=0,8/M=8: TV 0,906, thổi ×10,7. Tail mass dạng đóng theo Zipf
(V=128.000, M=64): spread 0,5/1,0/1,3/1,8 → 0,980/0,616/0,224/0,024 —
shortlist chỉ "đủ" khi phân phối đủ sắc; đuôi là thứ quyết định M cần
lớn bao nhiêu, không phải vocab.

**3. Giới hạn thật: token ngoài shortlist không bao giờ được thăng hạng.**
Boost +6 cho token hạng 20 (M=8): oracle toàn vocab cho p=0,638 và argmax,
DSpruce giữ p=0,0043 — kênh sửa không chạm tới nó. Hạng 60/M=32: oracle
0,377 vs 0,0015; hạng 200/M=128: 0,155 vs 0,0005. Trong shortlist thì khớp
oracle tới 1e-12. Nghĩa là chất lượng shortlist ban đầu (từ parallel
drafter) là trần cứng: correction chỉ sắp xếp lại ứng viên đã có mặt,
không cứu được ứng viên bị bỏ sót — đúng chỗ parallel drafter yếu nhất
khi token trước đổi hướng bất ngờ.

**4. Acceptance: DSpruce gần oracle, renormalize sụp.** Kịch bản xung đột
(token hạng 30 là tiếp nối thật, favourite song song bị nén, strength=2):
acceptance parallel 0,877 / renormalize-in-shortlist 0,108–0,442
(M=4→64) / DSpruce 0,976 (M=4,16) và 1,000 (M=64, khi token xung đột lọt
shortlist) / oracle 1,000. Strength=3: parallel 0,857, DSpruce M=16 0,931,
M=64 1,000. Bước nhảy M=16→64 ở đây không phải "M lớn hơn tốt hơn" nói
chung — nó là việc token xung đột cụ thể có nằm trong shortlist hay không.

**5. Lấy mẫu chính xác vẫn phải trả giá ở đuôi.** Quyết định
shortlist-vs-tail là O(M) nhờ tổng đuôi tiền tính, nhưng *gọi tên* token
đuôi cụ thể cần quét/bảng alias/fallback — tỉ lệ rơi vào đuôi đúng bằng
tail mass: spread=1,0/M=64 là 0,562 (562 fallback/1.000 mẫu),
spread=1,3/M=64 còn 0,209. Greedy/argmax không trả giá này (max đuôi đã
tiền tính); sampling nhiệt độ cao thì có.

**6. Kế toán phép toán + đảo ngược số công bố.** Block 16, V=128.000,
M=32: full-vocab 2.048.000 ops/vị trí (1 branch) vs DSpruce 128.512
(15,9×; tiền tính đuôi O(V) một lần chi phối), 4 branch 63,0×, 16 branch
240,6× — chia sẻ tiền tính qua branch là nơi hệ số nhân thật nằm.
Mean acceptance >12 tại N=256 hàm ý acceptance mỗi token α ≥ 0,923
(α=0,90 → E=9,0; α=0,95 → E=19,0). Speedup 11,4× ở tỉ lệ việc draft còn
1%/5% hàm ý chi phí cố định 7,9%/4,0%; ở tỉ lệ 10% thì hàm ý âm — tức
việc còn lại sau DSpruce phải dưới ~8,8% tổng thì 11,4× mới khả thi.

## v0.15.0 — Null expert MoE: hiệu chỉnh bias, lịch null-aware (NuXS-style)

NuXS (arXiv:2612.27681, 17/12/2026) thêm một hàng router "null" đầu ra 0
vào MoE có sẵn (null-cycling), rồi làm kernel + expert parallelism nhận
biết null: chỉ route thật mới được tính/cân bằng/truyền thông, shape
tĩnh vẫn giữ cho CUDA Graph. Tác giả báo 50% null giảm latency lớp MoE
35,2% training 32K token, 34,1–43,6% serving, so lý tưởng FLOPs 43,6%;
mục tiêu 75% null, hàng null hiệu chuẩn đạt loss 0,49 so 0,90 khởi tạo 0.
Module `tile_delta/null_expert.py` tách cơ chế trên token tổng hợp: mỗi
token có nhu cầu ẩn (hỗn hợp dễ/khó), mỗi slot trong K=8 có giá trị biên
thật (nhu cầu × decay theo slot × nhiễu), router thấy giá trị qua nhiễu
dự đoán; slot thành null khi giá trị dự đoán dưới bias của hàng null.
Giá trị bị bỏ là proxy chất lượng, không phải NTP loss.

**1. Hiệu chỉnh là toàn bộ trò chơi ở điểm khởi đầu.** Bias=0 (zero-init)
cho đúng 0% null — hàng null không bao giờ thắng slot có giá trị dự đoán
dương. Bisection trên bias chạm đúng mục tiêu 25/50/75% (bias
0,096/0,225/0,619): bias hiệu chuẩn chính là quantile của giá trị dự
đoán, nên "hiệu chuẩn" rẻ — cái đắt là biết phân phối nào để hiệu chuẩn
(mục 5).

**2. Ở cùng tỉ lệ null, chọn đúng slot để bỏ quan trọng hơn tỉ lệ.**
Giá trị thật bị bỏ: null 25/50/75% → calibrated 0,036/0,117/0,310,
oracle (bỏ slot ít giá trị nhất thật) 0,030/0,105/0,285, cap cứng mỗi
token giữ đều số slot 0,131/0,327/0,600, bỏ ngẫu nhiên ≈ đúng tỉ lệ
null. Calibrated chỉ cách oracle 12–19% tương đối ở nhiễu dự đoán mặc
định; cap cứng tệ gấp ~2,8 lần calibrated ở 50%.

**3. Thích ứng thắng nhờ nhu cầu không đồng đều — và chỉ nhờ thế.**
Nhu cầu gần đồng đều: calibrated 0,241 vs cap 0,327 (1,36×, phần thắng
còn lại là decay theo slot). Mặc định dễ/khó lệch: 2,79×. Lệch mạnh
(10% token khó gấp 30 lần): 0,063 vs 0,329 (5,20×). Null rơi đúng chỗ:
ở 50%, token dễ null 73,8% slot, token khó 8,3%; slot đầu 29,1%, slot
cuối 68,5%. Nhưng 15,5% token mất hết slot ở mục tiêu 50%, và 50,7% ở
75% — lớp MoE thành identity cho nửa số token, điều loss 0,49 của tác
giả phải gánh.

**4. Nhiễu dự đoán là thuế chất lượng.** Null 50%: pred_noise
0/0,25/0,45/0,8/1,5 → bỏ 0,105/0,109/0,117/0,143/0,216 (oracle 0,105).
Dự đoán hoàn hảo = oracle; nhiễu gấp ~3 mặc định làm giá trị bị bỏ gấp
đôi oracle. Hàng null chỉ tốt bằng khả năng router xếp hạng giá trị biên
— huấn luyện tiếp (continued training của NuXS) chính là mua khả năng đó.

**5. Bias hiệu chuẩn trôi theo phân phối.** Hiệu chuẩn ở nhu cầu gốc,
áp lên phân phối nhu cầu ×2,4: null rơi 50% → 24,7% (tiết kiệm biến mất
một nửa mà không ai báo). Bộ điều khiển tích phân trên log-bias khôi
phục: gain 2,0 về 0,49 sau 4 batch; gain 0,6 còn 0,476 sau 10 batch;
gain 4,0 vọt 0,569 ở batch 2 rồi dao động quanh mục tiêu. Hiệu chuẩn
một lần là không đủ khi workload đổi — cần vòng điều khiển, và gain là
đánh đổi tốc độ/dao động kinh điển.

**6. Lịch: cân bằng route thật mới là phần khó, không phải bỏ null.**
8192 token, null 50%, 64 expert/8 thiết bị: padded xử lý 81.920 slot
(capacity factor 1,25) và truyền 65.536 payload bất kể null; null-aware
xử lý 33.024, truyền 32.769. Nhưng khi expert phổ biến lệch (skew 0,8),
phân vùng tĩnh cho tải max thiết bị 13.322 so mean 4.096 (3,25× —
straggler ăn hết tiết kiệm), cân bằng LPT trên route thật kéo về 4.130;
skew 1,2: tĩnh 18.203, cân bằng 4.711, còn padded bỏ tràn 25.865 route
thật vì capacity tĩnh. Bucket static-shape phạt batch nhỏ: T=16 bucket
1024 xử lý gấp 16 lần route thật, T=64 bucket 256 gấp 1,99×, T≥1024
lãng phí ≤3% — khớp việc tác giả chỉ báo số đẹp ở ≥16 token và median
87–95% lý tưởng ở ≥4K token.

**7. Đảo ngược số công bố.** Null 50% mà lý tưởng FLOPs chỉ giảm 43,6%
hàm ý 12,8% lớp MoE không co được (attention/norm/router). Training giảm
35,2% = 80,7% của lý tưởng; serving FP8 34,1–39,6% = 78,2–90,8%, BF16
39,3–43,6% = 90,1–100%. Trong proxy ở đây, null 50% giảm latency 43,5%
so all-real chính xác nhưng 50,7% so baseline padded capacity-1,25 —
baseline có padding làm % giảm vượt cả lý tưởng FLOPs, nên đọc % giảm
phải hỏi baseline là gì.

## v0.16.0 — Khôi phục KV chồng lấp dự báo cho agent gọi tool (ToolKV-style)

ToolKV (arXiv:2612.27994, 17/12/2026) xử lý agent luân phiên inference
và chờ tool dài/biến thiên: KV cache tái dùng được hoặc chiếm bộ nhớ GPU
(chặn request khác) hoặc bị offload rồi phải khôi phục trước lượt sau.
Chương trình tool-call đang tiến triển ước lượng khi nào cache cần dùng
lại, token suffix mới quyết định phần khôi phục chồng lấp được với tính
toán; khôi phục hai giai đoạn — bulk prefetch một phần khi tool chạy,
layerwise khi prefill suffix. Tác giả báo mean model-serving time giảm
34,1–47,9% so Continuum qua 4 arrival rate (vLLM + LMCache). Module
`tile_delta/tool_kv.py` tách cơ chế bằng mô phỏng sự kiện rời rạc: job
đến Poisson, 6 lượt, decode ~1,0 + prefill suffix ~0,35, KV 6→10 đơn vị,
chờ tool lognormal trung vị 6, trần bộ nhớ 160, 16 slot tính toán, băng
thông khôi phục 6 đơn vị/thời gian; mọi chính sách chạy trên cùng luồng
job (5 seed × 240 job/ô). Retain bị evict khi áp lực bộ nhớ (evict cache
chờ có giờ quay lại xa nhất) — không có eviction thì retain deadlock:
mọi byte bị người chờ giữ, không slot nào khởi động được.

**1. Forecast-overlap thắng offload 28–38%, và khoảng thắng nở theo tải.**
Mean serving time theo arrival rate 0,4/0,7/1,0/1,4: offload
2,581/2,611/3,449/8,859; forecast 1,825/1,869/2,196/5,489 (giảm
29,3/28,4/36,3/38,0%); oracle dự báo hoàn hảo 1,546/1,552/1,741/5,130.
Retain thắng ở tải thấp (1,536 ở rate 0,4, ngang oracle) rồi sụp khi bộ
nhớ thành nút thắt (9,288 ở 1,4 — tệ hơn cả offload). Đây đúng hình dạng
số công bố 34,1–47,9% qua 4 arrival rate, dù mô phỏng không tái lập hệ
thống của tác giả.

**2. Sai số dự báo là thuế chính, và cập nhật dự báo giữa chừng trả lại
một phần.** σ dự báo 0 → 0,25 → 0,5 → 1,5: forecast 1,611 → 1,936 →
2,020 → 2,122 (σ=0 trùng oracle); bộ nhớ prefetch sớm nằm idle
0 → 10,9 → 15,1 → 19,5 đơn vị·thời gian/job. Cập nhật dự báo ở giữa
chờ (tiến độ chương trình, sai số giảm nửa) kéo 2,020 → 1,902 ở σ=0,5
và idle 15,1 → 6,5 — nhưng không về được oracle 1,611: phần dự báo sai
về phía sớm đã giữ bộ nhớ, phần sai về phía muộn đã lỡ cửa sổ prefetch.

**3. Suffix dài là cửa sổ chồng lấp miễn phí — nhưng cũng là tải.**
Restore lộ (không chồng lấp được) của forecast theo suffix
0,05/0,35/1,0/2,0: 0,962/0,669/0,282/0,052, trong khi offload serial lộ
đủ 1,400 mọi mức. Nhưng suffix 2,0 chiếm slot tính toán lâu đến mức
hàng đợi nổ (offload 18,601, forecast 6,800): token tool-result dài vừa
giấu restore vừa ăn throughput — hai hiệu ứng ngược nhau cùng một núm.

**4. Bulk fraction bão hòa quanh 0,7–0,9.** bulk 0 (chỉ layerwise)
2,332; 0,3 → 2,185; 0,5 → 2,085; 0,7 → 2,020; 0,9 → 2,012; 1,0 →
2,019. Đẩy bulk lên 1,0 không thêm gì ngoài occupancy 0,630 → 0,677 và
eviction 0,94 → 1,21/job: phần đuôi để layerwise giấu sau prefill rẻ
hơn giữ bộ nhớ sớm — đúng lý do thiết kế hai giai đoạn tồn tại.

**5. Trần bộ nhớ quyết định chính sách nào đúng.** Cap
80/120/160/240/∞: retain 30,655/9,029/2,720/1,743/1,414; forecast
19,651/4,108/2,020/1,828/1,827. Bộ nhớ vô hạn retain thắng tuyệt đối
(không restore, không evict); cap 240 forecast đã ngang retain; cap
≤160 retain thua cả offload vì eviction 3,95–4,91 lần/job biến "giữ
nguyên" thành offload bất đắc dĩ cộng hàng đợi. Forecast gần như không
đổi từ cap 240 lên ∞ — nó chỉ cần bộ nhớ đúng lúc, không cần nhiều.

**6. Chờ tool dài không giúp forecast nhiều như trực giác.** Trung vị
chờ 1/3/6/12/24: forecast 1,957/1,956/2,020/2,054/2,038 — gần phẳng,
vì cửa sổ prefetch cần thiết chỉ dài bằng thời gian bulk (~1,2 đơn vị);
chờ dài hơn chỉ thêm cơ hội dự báo sai và giữ bộ nhớ idle. Retain cải
thiện nhẹ theo chờ dài (2,720 ở 6 → 2,549 ở 24) vì ít job cùng chờ hơn
trên mỗi đơn vị tải. Băng thông khôi phục là núm mạnh hơn: bw
2/4/6/12/24 cho saving forecast so offload 17,1/42,6/29,5/22,6/16,0%
— đỉnh ở băng thông trung bình, nơi restore đủ đắt để đáng giấu nhưng
chưa đắt đến mức hàng đợi nuốt mọi chính sách.

**7. Đảo ngược số công bố.** Giảm serving time 34,1–47,9%: nếu
ToolKV xóa 100% chi phí restore-lộ + hàng đợi liên quan, chi phí đó
chiếm 34,1–47,9% serving time baseline; xóa 80% thì chiếm
42,6–59,9%; xóa 60% thì 56,8–79,8%. Tức ở baseline Continuum, ít nhất
một phần ba thời gian phục vụ là chờ khôi phục/hàng đợi bộ nhớ chứ
không phải tính toán — con số chỉ khả thi khi KV lớn, băng thông
CPU↔GPU là nút thắt, và arrival rate đủ cao để bộ nhớ tranh chấp,
đúng chế độ mô phỏng ở mục 1/5/6.


## v0.17.0 — Xóa chọn lọc theo khóa cho full attention (Delta-Softmax-style)

Delta-Softmax Attention (arXiv:2612.20844, nộp 13/12/2026, v2 15/12) làm
full softmax attention xóa được: kernel cosine có ngưỡng chỉ decay một
entry KV cũ khi khóa ghi sau giống nó (khóa trực giao decay đúng 0), xóa
căn page + Survival-Time RoPE biến decay mềm thành loại page vật lý. Tác
giả báo adapt Qwen3.5-9B đóng băng bằng 0,38% tham số thắng full memory
trên LongBench v2 (54,87% vs 53,28% trong pool 2048 MB cố định), state
262K token thu 12,0× ở 0,0 B/tok biên. Module `tile_delta/delta_softmax.py`
tách cơ chế trên luồng fact tổng hợp có ground truth: 40 fact bền ghi một
lần đầu luồng, 40 fact trạng thái ghi đè liên tục, 40 draft mở/đóng, 35%
filler mới không bao giờ bị ghi đè hay được hỏi; nửa số entity nằm trong
cặp "twin" cos 0,94. Survival của entry nhân `exp(-κ·max(0, cos-τ))` ở
mỗi lần ghi sau; so append/age-decay/sliding-window/xóa theo token/xóa
theo page/oracle trên cùng luồng (4 seed × 4.000 token/ô, τ=0,9, κ=20).

**1. Xóa theo khóa tách được hai việc mà decay theo tuổi trộn lẫn.**
Append giữ recall fact bền 1,000 nhưng latest-value chỉ 0,550 (stale mass
0,436 — bản ghi cũ thắng bản mới gần nửa số lần). Age-decay cải thiện
latest lên 0,725 nhưng stale vẫn 0,394 và trọng số fact bền về 0,000.
Delta token-level: recall 1,000, latest 0,925, stale 0,068, sống 41,7%
token. Oracle (chỉ giữ bản mới nhất của entity được hỏi) sống 2,0% —
khoảng cách 41,7% vs 2,0% gần như toàn bộ là filler không ai hỏi tới.

**2. Ngưỡng τ là núm bảo vệ twin, và nó có vách.** τ=0,5: recall fact bền
sụp 0,706, trọng số còn 0,057 — ghi đè của twin cos 0,94 xóa lây fact bền
kề nó. τ=0,85 vẫn 0,744. τ=0,90 nhảy lên 1,000 (trọng số 0,725); τ=0,95
(cao hơn cos twin) trọng số 1,000 và latest đạt 1,000, nhưng stale tăng
0,202 vì bản ghi cũ của chính entity cũng chết chậm hơn (cần 4,61 lần ghi
đè thay 2,30); τ=0,99 cần 23 lần ghi đè, latest rơi 0,762, sống 74,4%.
κ cũng có điểm ngọt: κ=6 latest 0,950/sống 50,9%, κ=12 latest 0,963,
κ=40 latest rơi 0,744 vì xóa lây twin mạnh trở lại. Cặp (τ, κ) phải đặt
theo phổ cos của khóa thật, không có mặc định an toàn phổ quát.

**3. Theo độ dài luồng, decay tuổi chết còn xóa khóa thì không.** Recall
fact bền ở N=1k/4k/16k/64k: delta 1,000 mọi mức (sống 56,5% → 35,0%,
tiến về sàn filler 35%); age-decay 1,000/0,925/0,500/0,438 (0,5 là mức
đoán mò — fact bền đã bị decay về 0, đáp án chỉ còn nhiễu twin/filler);
sliding window 1.000 tương tự. Đây đúng tuyên bố trung tâm của paper,
và nó đứng vững trong mô phỏng: decay gắn với *nội dung ghi đè*, không
gắn với tuổi, nên fact không ai ghi đè thì không già đi.

**4. Nhưng xóa căn page gần như vô dụng nếu token chết rải đều.** Token
sống 41,7% nhưng page sống: page 4 token 86,1%, page 16 là 99,9%, page
64/256 là 100% — mọi page đều chứa ít nhất một filler/fact bền/bản mới
nhất, nên không page nào trống để loại vật lý. Gom token churn (state/
draft) vào vùng riêng: page 16 còn 51,1%, page 64 còn 56,0%, vẫn trên
mức token 41,7%. Page-aligned erasure chỉ trả tiền khi *placement* gom
token cùng vòng đời vào cùng page — trong attention thật, thứ tự token
là thứ tự văn bản, nên điều kiện này là giả định mạnh nhất của thiết kế,
không phải chi tiết cài đặt.

**5. Filler đặt sàn cứng.** Tỉ lệ filler 0/0,2/0,35/0,6/0,9: token sống
6,4/26,3/41,7/65,6/95,0%. Nội dung mới không bị ghi đè thì xóa chọn lọc
theo khóa không có lý do gì để xóa — đúng về mặt ngữ nghĩa, nhưng nghĩa
là bộ nhớ vẫn tăng tuyến tính theo lượng nội dung mới. "Constant-memory"
chỉ đúng trên luồng mà hầu hết token ghi đè/đóng token cũ (draft, trạng
thái, suy luận nháp), không đúng trên văn bản mới liên tục.

**6. Dung lượng chống xóa nhầm tăng theo chiều — dạng mũ thật.** Số lần
ghi không liên quan để survival fact bền giảm một nửa (giải tích,
κ=20): dim 8/τ0,9 chỉ 254; dim 16: 7.184; dim 32: 7,26 triệu; dim 64:
~7×10¹². Nhưng τ thấp phá hết: dim 32/τ0,5 chỉ 283 lần ghi. Twin cos
0,8/0,9 vô hại tuyệt đối (trọng số 1,000 — dưới ngưỡng), cos 0,98/0,995
recall rơi 0,744: nguy cơ không nằm ở khóa ngẫu nhiên mà ở khóa *gần
trùng có chủ đích* (entity giống nhau, diễn đạt lại).

**7. Đảo ngược số công bố.** Thu 12,0× ở 262K nghĩa là 8,3% token còn
sống (21.845 token). Nếu filler (nội dung mới không ghi đè) chiếm 35%
như mô phỏng mặc định thì bất khả thi — riêng filler đã vượt ngân sách
sống; filler 5% đòi xóa 96,5% phần còn lại; filler 0% đòi xóa 91,7%.
Pool 2048 MB/262.144 token = 8.192 B/tok full, /12 còn 683 B/tok cư trú;
"0,0 B/tok biên" đòi số token sống bão hòa, tức gần như mọi token mới
phải ghi đè/đóng một token cũ. Con số của tác giả khả thi đúng trong chế
độ suy luận dài đầy draft/trạng thái bị ghi đè — và không chuyển nguyên
vẹn sang ngữ cảnh văn bản mới.


## v0.18.0 — Định tuyến kernel theo token giữa KV cache và state hồi quy (Ark-style)

Attention Routing Kernels (Ark, arXiv:2612.06276 "Not Every Token
Deserves Softmax", nộp 03/12/2026) chọn kernel attention riêng cho
từng token, ở từng layer và KV group: router học được gửi mỗi token
vào đúng một trong hai bộ nhớ — token cần kernel exponential ở lại KV
cache, còn lại gấp vào recurrent state kích thước cố định — và mọi
query đọc cả hai. Tác giả báo model 400M–2B cạnh tranh Transformer với
bộ nhớ ít hơn ~90% (ít hơn hybrid softmax/linear 25–53%), decode 64K
nhanh 1,8× GLA hybrid và 3,8× FlashAttention-4. Module
`tile_delta/ark_routing.py` tách cơ chế trên luồng liên kết tổng hợp
có ground truth: 5% token là "needle" khóa duy nhất giá trị dấu ngẫu
nhiên được hỏi cuối luồng (cần kernel exponential để nhớ chính xác),
95% là filler cụm quanh 24 prototype giá trị dùng chung (state tuyến
tính `S = Σ k·v` nắm được). Mọi router giữ đúng 10% token trong KV,
phần còn lại gấp vào state; query trộn readout softmax với readout
tuyến tính. So full/linear/oracle/learned (điểm = is_needle + nhiễu
Gaussian)/novelty (không giám sát, khoảng cách tới tâm cụm leader
trên tiền tố luồng)/random/recency/anti trên cùng luồng (4 seed ×
1.600 token, dim 32).

**1. Toàn bộ lợi ích nằm ở routing, không nằm ở việc thu nhỏ cache.**
Cùng ngân sách KV 10%, cùng bộ nhớ 11,0% của full: oracle needle
recall 0,984, novelty 0,946, learned (σ=0,5) 0,826 — còn random 0,557,
recency 0,551, anti 0,512, tức ngang linear thuần 0,501 (đoán mò) dù
vẫn tốn gấp 11 lần bộ nhớ của linear (1,0%). Thu nhỏ cache mà không
biết giữ token nào thì gần như không mua được recall; router đúng mới
là thứ mua. Ngược lại filler aggregate: random/recency/anti đạt 1,000
còn oracle 0,979 — giữ filler trong KV giúp câu hỏi aggregate, giữ
needle giúp câu hỏi chính xác, hai loại query kéo ngân sách ngược
nhau.

**2. Router không giám sát novelty gần chạm oracle — khi filler thật
sự cụm.** Novelty giữ 92,4% needle mà không cần nhãn, recall 0,946 so
oracle 0,984. Nhưng độ nhạy với độ cụm của filler rất cao: nhiễu
prototype 0,12 → 0,18 (cos filler–prototype ~0,83 → ~0,71) làm
needle-retained sụp 0,945 → 0,560. Tín hiệu "token lạ" chỉ tồn tại khi
phần còn lại của luồng đủ giống nhau; trên văn bản thật, độ cụm đó là
thứ router học được phải tự tìm, không phải mặc định.

**3. AUC router cao vẫn thua ngân sách đuôi.** Learned router σ=0,5 có
AUC 0,921 nghe rất tốt nhưng chỉ giữ 68,2% needle trong ngân sách 10%
(recall 0,826); σ=0,25 (AUC 0,998) mới giữ 99,6%. Nguyên nhân: ngân
sách là top-10% của phân phối điểm, nên thứ quyết định là đuôi phải
của điểm filler (95% luồng) chứ không phải độ tách trung bình mà AUC
đo. Báo cáo chất lượng router bằng AUC sẽ lạc quan hơn thực tế vận
hành ở ngân sách chặt; metric đúng là recall@budget.

**4. Trộn hai bộ nhớ là núm ẩn, gate theo cos sửa được.** Trộn cố định
γ·softmax + (1−γ)·linear: γ=0,5 oracle recall chỉ 0,801 (state nhiễu
kéo đáp án đúng xuống), γ=0,7 là 0,979, γ≥0,9 mới 1,000 — nhưng
γ=1,0 (bỏ state) làm random-router filler vẫn 1,000 còn learned
needle 0,836. Gate theo cos tốt nhất của token giữ lại (≥0,6 tin
softmax, ngược lại tin state) cho oracle 1,000/learned 0,839/filler
0,972–1,000 cùng lúc, không cần chỉnh γ. Query "biết mình có tìm thấy
token khớp hay không" quan trọng ngang router ghi.

**5. State tuyến tính chết vì giao thoa, và chết theo sqrt(N/dim).**
Linear thuần needle 0,501–0,535 ở mọi N=400–6.400 (giao thoa
sqrt(0,9N/32) = 3,4 → 13,4 lần tín hiệu một token), trong khi oracle
giữ 0,941 → 0,978 và bộ nhớ tiến về đúng sàn ngân sách 14,1% → 10,3%.
Tăng dim state 8 → 128 không cứu needle linear (0,465–0,561, vẫn đoán
mò) nhưng cứu filler aggregate 0,688 → 0,979: state chứa được số
aggregate phân biệt cỡ dim (24 prototype cần dim ≳ 64), còn recall
chính xác từng token thì không có dim thực tế nào chứa nổi N token.
Đây đúng là đường biên kernel exponential/tuyến tính mà paper khai
thác.

**6. Bão hòa khi mật độ needle vượt ngân sách.** Ngân sách KV 10%:
needle 1–10% oracle recall 0,974–1,000; needle 20% trần giữ lại 50%
recall rơi 0,759; needle 40% trần 25% recall 0,634, learned gần bằng
oracle (0,628) vì cả hai cùng chạm trần ngân sách — router giỏi hết
giá trị khi ngân sách là nút thắt. Ark chỉ thắng khi tỉ lệ token thật
sự cần softmax nhỏ hơn ngân sách giữ lại; đó là giả định phân phối
của dữ liệu, không phải tính chất kiến trúc.

**7. Định tuyến theo layer là nơi tiền nằm.** Nếu mỗi token cần
softmax ở một layer với xác suất 10% độc lập giữa các layer, định
tuyến theo token (một quyết định cho mọi layer) phải giữ hợp của 32
layer = 96,6% token — gần như full cache — trong khi định tuyến theo
layer/KV group giữ đúng 10% mỗi layer (chênh 9,66×). Ngay cả khi nhu
cầu chia sẻ 90% giữa các layer, hợp vẫn 18,7% (1,87×). Chi tiết "mỗi
token, mỗi layer, mỗi KV group" trong abstract không phải trang trí:
nó là phần lớn của con số tiết kiệm, và nó đòi nhu cầu softmax của
cùng một token khác nhau giữa các layer.

**8. Đảo ngược số công bố.** Ít hơn 90% bộ nhớ ở 64K/dim128 hàm ý giữ
lại ~9,9% token trong KV (state cố định chỉ đóng 0,1 điểm phần trăm ở
độ dài đó; ở N=1.600 nó đóng 1,0 điểm). Ít hơn hybrid 25–53% hàm ý
hybrid tự nó đã ở 13,3–21,3% bộ nhớ full. Decode nhanh 3,8×
FlashAttention-4 nếu chi phí tỉ lệ byte đọc hàm ý đọc tương đương
26,1% token mỗi bước — cao hơn nhiều so với 9,9% giữ lại, tức hoặc
decode còn chi phí cố định lớn (đọc state, kernel overhead, MLP),
hoặc tỉ lệ giữ lại khi decode dài hơn tỉ lệ bộ nhớ trung bình báo
cáo. Nhanh 1,8× GLA hybrid hàm ý hybrid đọc 47,4% byte của full
softmax. Ba con số nhất quán với nhau đúng trong chế độ: ~10% token
cần softmax, nhu cầu khác nhau theo layer, và decode bị chi phối một
phần bởi chi phí ngoài KV.


## v0.19.0 — Tương tác attention→MLP biến mất theo độ sâu (Beyond Stability-style)

Beyond Stability (arXiv:2612.26055, 16/12/2026) viết block Transformer
dạng X′ = X + a_L·A(X) + b_L·M(H), H = X + c_L·A(X): a_L/b_L là hệ số
co giãn residual (Depth-μP L^-1/2, CompleteP L^-1), c_L là lượng đầu
ra attention đi vào đầu vào MLP. Block tuần tự chuẩn buộc c_L = a_L
("tied"); tác giả chứng minh tương tác tích lũy
b_L·Σ[M(X+c_L·A(X)) − M(X)] khi đó suy giảm theo độ sâu (Depth-μP
O(L^-1/2); CompleteP O(L^-3/2) lúc khởi tạo, O(L^-1) sau một bước
gradient), còn c_L = Θ(1) độc lập gỡ được hệ số suy giảm đó; lợi ích
nhạy với c_L nên gate thích ứng signed SiLU/linear thắng sigmoid chỉ
dương. Module `tile_delta/depth_interaction.py` mô phỏng cơ chế lúc
khởi tạo: block ngẫu nhiên một token (attention tanh tuyến tính, MLP
ReLU hai lớp), truyền đúng phân rã trên, không huấn luyện, không
chuẩn hóa; mọi ô trung bình 4 seed, L = 4–1.024.

**1. Dốc log-log khớp dự đoán tổng không kết hợp.** Tương tác tích
lũy RMS: Depth-μP tied 0,314 → 0,025 (L=4 → 1.024, dốc khớp −0,454 so
dự đoán −1/2), CompleteP tied 0,080 → 0,00002 (dốc −1,497 so −3/2).
Hệ số độc lập c=1: Depth-μP phẳng 0,60–0,81 (dốc +0,036 — tương tác
giữ O(1)), CompleteP còn suy giảm 0,284 → 0,019 (dốc −0,494): gỡ c
khỏi a_L gỡ đúng một hệ số 1/a_L (tỉ lệ độc lập/tied ở L=1.024 là
29,1× so √L=32 và 949× so L=1.024), nhưng với block ngẫu nhiên không
kết hợp, CompleteP độc lập vẫn còn hệ số b_L·√L = L^-1/2 — muốn O(1)
ở CompleteP cần thêm kết hợp/điều kiện của bài báo, không chỉ c=Θ(1).

**2. Tách c không phá ổn định — ở c vừa.** RMS dòng residual cuối:
CompleteP 1,13–1,18 mọi L và mọi chế độ (tied/độc lập trùng nhau tới
2 chữ số); Depth-μP 1,61 → 2,96 tied, 1,67 → 3,10 độc lập (tương quan
X với A/M làm dòng phình chậm, c=1 chỉ cộng ~5%). Đầu vào MLP RMS ở
L=1.024: tied 1,97/1,13 so độc lập 2,14/1,30 (Depth/Complete) — H to
hơn thấy rõ nhưng b_L nhỏ nên không nổ dòng. Quét c tại L=128: tương
tác mỗi block tuyến tính theo c (0,091 ở c=0,125 → 3,049 ở c=4,
Depth-μP; ReLU thuần nhất nên không bão hòa), nhưng RMS cuối Depth-μP
2,65 (c≤0,25) → 2,82 (c=1) → 3,34 (c=2) → 5,73 (c=4): c quá tay phá
ổn định Depth-μP, còn CompleteP miễn nhiễm (1,14–1,15 mọi c) vì
b_L = 1/128 nuốt hết.

**3. Tổng tương tác gần như không kết hợp.** Hệ số kết hợp
‖ΣI‖/(√L·mean‖I‖) = 1,00–1,18 mọi chế độ/độ sâu: các block ngẫu
nhiên cộng theo căn bậc hai, không cộng tuyến tính — đó là lý do dốc
ở mục 1 là b_L·√L·c_L chứ không phải b_L·L·c_L. Block tuần tự tied ở
L=1.024 vì thế hành xử như block parallel (tương tác 0,025/0,00002
so dòng RMS ~3/1,1) nhưng vẫn trả chi phí tuần tự — đúng luận điểm
"trả giá tuần tự, mất cả lợi ích tương tác lẫn lợi ích song song".

**4. Hệ số tối ưu di chuyển theo nhiễu.** Mô hình đồ chơi tín
hiệu+nhiễu (tương tác phải giao tín hiệu 1, nhiễu tỉ lệ c): c\* =
0,99/0,92/0,80/0,50/0,20 khi nhiễu 0,1/0,3/0,5/1/2; MSE tại c=1 bằng
MSE tối ưu khi nhiễu ≤0,3 nhưng bằng cả việc tắt tương tác (MSE 1,0)
khi nhiễu = 1 và tệ gấp 17 lần tối ưu khi nhiễu = 2. "c=1 độc lập" là
điểm khởi đầu, không phải hằng số — khớp quan sát của tác giả rằng c
tốt nhất đổi theo độ sâu/quá trình huấn luyện.

**5. Gate sigmoid thua vì dấu, không vì độ lớn.** Khi hệ số tối ưu
c\* có 40% âm, MSE sau khi khớp thang tối ưu cho từng họ gate:
linear 0,192 < signed SiLU 0,391 < sigmoid 0,717 < cố định 0,986.
Sigmoid không bao giờ âm (0% gate âm, MSE riêng phần âm 1,627) nên
mọi c\* âm đều sai ít nhất |c\*|; signed SiLU âm được nhưng sàn
−0,278·thang chặn nó (MSE phần âm 0,596), linear không sàn nên thắng
trong mô hình này. Ngược lại khi c\* toàn dương, sigmoid 0,033 thắng
linear 0,192 — gate chỉ dương chỉ là lựa chọn sai khi bài toán thật
sự cần attention chống lại đầu vào MLP, và tỉ lệ âm càng cao khoảng
cách càng mở (neg 0,1: 0,224 so 0,192; neg 0,5: 0,858 so 0,194).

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
- `tile_delta/trace_events.py` — luồng sự kiện tổng hợp + decoder
  ngưỡng/anchor/rescue/feedback, lọc mảnh, metric P/R/F1 theo sự kiện.
- `benchmarks/bench_trace_events.py` — 7 bảng anchor/candidate ở trên.
- `tile_delta/ray_lift.py` — tia tổng hợp hai lớp vật, decoder
  rank-one/bias/hàng xóm/depth-aware/multi-head, mô hình chi phí lifting.
- `benchmarks/bench_ray_lift.py` — 7 bảng rank-one vs multi-head ở trên.
- `tile_delta/simplex_flow.py` — tâm simplex/ngẫu nhiên/trôi, khôi phục
  posterior dạng đóng + least squares KKT, decoder chiếu/clip/làm sắc,
  phần dư open-set, metric khôi phục.
- `benchmarks/bench_simplex_flow.py` — 7 bảng khôi phục posterior.
- `tile_delta/phase_moe.py` — router MoE theo pha khử nhiễu, chiến lược
  FCFS/gom pha/pool giới hạn, scheduler cửa sổ nhìn trước, mô hình latency
  nạp trọng số + đảo ngược số liệu công bố.
- `benchmarks/bench_phase_moe.py` — 7 bảng expert explosion ở trên.
- `tile_delta/decision_router.py` — bài toán quyết định tổng hợp có
  posterior thật, router đọc riêng/đọc chung nút thắt hạng thấp, hiệu
  chuẩn (ECE/Brier/NLL, temperature scaling), abstain theo chi phí, lỗi
  tương quan, thiên vị vị trí + trung bình hoán vị.
- `benchmarks/bench_decision_router.py` — 8 bảng hiệu chuẩn/abstain ở trên.
- `tile_delta/reanchor.py` — trường ODE tổng hợp có bùng tốc, cache cố
  định/thích ứng theo phơi nhiễm hiệu chuẩn defect, tín hiệu định tuyến
  Spearman, đảo ngược speedup.
- `benchmarks/bench_reanchor.py` — 8 bảng tái neo thích ứng ở trên.
- `tile_delta/cluster_attention.py` — cụm key tổng hợp (hình dạng,
  tương quan, value-key correlation), ước lượng điểm attention bậc
  nhất/bậc hai đường chéo/đầy đủ, truy xuất hybrid, mô hình chi phí
  byte + đảo ngược speedup.
- `benchmarks/bench_cluster_attention.py` — 8 bảng ước lượng cụm ở trên.
- `tile_delta/staged_search.py` — cây suy luận tổng hợp có chất lượng ẩn,
  Best-of-N/beam tín hiệu nội tại/staged base-completion + đáp án mốc,
  kế toán ngân sách segment, prune-error/p-regret.
- `benchmarks/bench_staged_search.py` — 8 bảng tìm kiếm theo giai đoạn ở trên.
- `tile_delta/kv_precision.py` — cặp pre-RoPE tổng hợp (hiệp phương sai
  khóa + năng lượng query), đường cong rate–distortion giải tích, phân
  bổ uniform/key-only/query-only/water-filling/greedy/DP, codebook
  Lloyd có/không trọng số query, lỗi attention đầu-cuối, kế toán
  overhead codebook theo ngữ cảnh.
- `benchmarks/bench_kv_precision.py` — 8 bảng nén KV ở trên.
- `tile_delta/append_distortion.py` — block lịch sử tổng hợp, hệ số méo
  hiện tại/partition/tương lai, phân bổ uniform/current/AOD/partition/
  oracle, bất biến lệch thang chung, tương quan codebook, đảo ngược KL.
- `benchmarks/bench_append_distortion.py` — 8 bảng méo khi append ở trên.
- `tile_delta/seal_kv.py` — luồng key offset trôi + lệch thang, quantizer
  scalar/Lloyd/rotation/trellis 2D, offset none/causal/sealed/oracle,
  retrieval needle, kế toán bit hiệu dụng.
- `benchmarks/bench_seal_kv.py` — 8 bảng sealed-block/offset/trellis ở trên.
- `tile_delta/pano_patches.py` — điểm Fibonacci diện tích bằng nhau,
  layout equirect/tangent legacy/tangent adjusted theo cos(vĩ độ),
  đếm coverage theo băng vĩ độ, diện tích khối đặc/méo dạng đóng,
  mã vị trí 2D so 3D, đảo ngược số overlap công bố.
- `benchmarks/bench_pano_patches.py` — 8 bảng hình học patch cầu ở trên.
- `tile_delta/shortlist_correction.py` — logits Zipf tổng hợp, sửa
  shortlist + đuôi tiền tính so softmax toàn vocab/renormalize, thăng hạng
  bị bỏ sót, acceptance speculative, fallback lấy mẫu đuôi, kế toán ops,
  đảo ngược acceptance/speedup.
- `benchmarks/bench_shortlist_correction.py` — 8 bảng sửa serial shortlist
  ở trên.
- `tile_delta/null_expert.py` — token nhu cầu dễ/khó, slot giá trị biên
  thật + dự đoán nhiễu, hiệu chỉnh bias null, oracle/cap/random, trôi
  phân phối + bộ điều khiển, lịch padded/null-aware + bucket + cân bằng
  thiết bị, đảo ngược latency.
- `benchmarks/bench_null_expert.py` — 8 bảng null expert ở trên.
- `tile_delta/tool_kv.py` — mô phỏng sự kiện rời rạc agent gọi tool:
  retain/offload/forecast-overlap/cập nhật dự báo/oracle, trần bộ nhớ +
  eviction, bulk prefetch + layerwise overlap, đảo ngược số công bố.
- `benchmarks/bench_tool_kv.py` — 8 bảng forecast-overlap KV ở trên.
- `tile_delta/delta_softmax.py` — luồng fact bền/ghi đè/draft/filler +
  twin cos kiểm soát, survival hinge theo cos, xóa token/page, dung
  lượng xóa nhầm giải tích, đảo ngược số công bố.
- `benchmarks/bench_delta_softmax.py` — 8 bảng xóa chọn lọc theo khóa.
- `tile_delta/ark_routing.py` — luồng needle/filler liên kết, router
  oracle/learned/novelty/random/recency/anti cùng ngân sách KV, trộn
  softmax/state cố định + gate cos, mô hình bộ nhớ/decode theo layer,
  đảo ngược số công bố.
- `benchmarks/bench_ark_routing.py` — 8 bảng định tuyến kernel Ark.
- `tile_delta/depth_interaction.py` — block attention/MLP ngẫu nhiên,
  residual scaling Depth-μP/CompleteP, hệ số tương tác tied/độc lập/
  parallel, dốc log-log theo độ sâu, độ nhạy hệ số, họ gate
  sigmoid/linear/signed-SiLU.
- `benchmarks/bench_depth_interaction.py` — 8 bảng tương tác theo độ sâu.
- `tests/` — 316 test hành vi (12 tile-diff + 10 trace-events + 12 ray-lift
  + 14 simplex-flow + 12 phase-moe + 14 decision-router + 18 reanchor
  + 16 cluster-attention + 17 staged-search + 18 kv-precision
  + 17 append-distortion + 16 seal-kv + 23 pano-patches
  + 16 shortlist-correction + 21 null-expert + 18 tool-kv
  + 19 delta-softmax + 23 ark-routing + 20 depth-interaction).

## Nguồn

- StreamDelta: Computing Only What Changes in Streaming Video LLMs,
  arXiv:2612.28013 (nộp 17/12/2026). Số liệu ×3,2 / 64 stream / 6% là của
  tác giả công bố, repo này không tái lập hệ thống của họ.
- TraCE: Connecting the Points — Trajectory-Constrained Inference for
  Event-Based Tiny Object Detection, arXiv:2612.28083 (nộp 17/12/2026).
  Số liệu IoU 89,61% / +10,59 điểm trên EV-UAV là của tác giả công bố;
  repo này chỉ mô phỏng cơ chế gán anchor/candidate trên luồng tổng hợp.
- RayLift: Beyond Rank-One Lifting for 3D Occupancy Prediction,
  arXiv:2612.26376 (nộp 16/12/2026). Số liệu 45,4 RayIoU / 36,6 mIoU là
  của tác giả công bố; repo này chỉ mô phỏng giới hạn rank-one và định
  tuyến multi-head trên tia tổng hợp, head ở đây là prototype lớp cộng
  nhiễu (hào phóng hơn head học thật) nên số liệu là trần cơ chế.
- One Flow, Two Tasks: Direct Classification from Class-Structured Flow
  Matching, arXiv:2612.28154 (nộp 17/12/2026). Số liệu MNIST/CIFAR-10 là
  của tác giả công bố; repo này chỉ mô phỏng ánh xạ khôi phục posterior
  trên posterior tổng hợp, không huấn luyện flow nào.
- Phase-MoE: A Co-Design to Bound the Expert Explosion in Block Diffusion
  Language Models, arXiv:2612.27657 (nộp 16/12/2026). Số liệu −44,9%
  distinct / −31,8% kernel latency / +7,3% throughput là của tác giả công
  bố; repo này chỉ mô phỏng tổ hợp routing/scheduling trên router tổng
  hợp, regret điểm router là proxy chất lượng chứ không phải perplexity.
- NVIDIA Nemotron 3.5 Decision 8B, model card Hugging Face
  (phát hành 15/12/2026,
  https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16).
  Kiến trúc hai layout accuracy/throughput là của hãng công bố; repo này
  chỉ mô phỏng cơ chế hiệu chuẩn/abstain trên bài toán quyết định tổng
  hợp, không chạy model thật.
- DARC: Accelerating Video World Models at the Edge via
  Defect-Adaptive Reanchoring, arXiv:2612.29444 (nộp 17/12/2026). Số
  liệu ρ=0,95 / 2,4–3,0× / giảm 59–70% năng lượng là của tác giả công
  bố; repo này chỉ mô phỏng cơ chế tái neo trên trường ODE tổng hợp,
  không chạy world model thật.
- RetroInferV2: A Faster and More Accurate Sparse Attention Engine
  via Second-Order Estimation and GPU-Centric Fused Execution,
  arXiv:2612.25912 (nộp 16/12/2026). Số liệu hẹp khoảng cách
  30%/80%, latency −81,7%, throughput +67% là của tác giả công bố;
  repo này chỉ mô phỏng cơ chế ước lượng cụm trên key tổng hợp,
  không chạy LLM hay kernel GPU nào.
- Inference Scaling, arXiv:2612.27736 (nộp 17/12/2026). Số liệu hơn
  Best-of-N/Beam/Suffix MH và +18,3 điểm toán thi đấu là của tác giả
  công bố; repo này chỉ mô phỏng cơ chế tìm kiếm theo giai đoạn trên
  cây suy luận tổng hợp, không chạy LLM nào.
- DEFECT: Query-Calibrated Mixed-Precision KV Cache Compression for
  Long-Context LLM Serving, arXiv:2612.22714 (nộp 14/12/2026). Số liệu
  2,13 BPE / giảm 7,33× / speedup 1,59× là của tác giả công bố; repo
  này chỉ mô phỏng cơ chế phân bổ/codebook trên cặp tổng hợp Gaussian,
  không chạy LLM hay kernel Triton nào.
- AOD: Append-Observational Distortion for KV Cache Compression,
  arXiv:2612.27765 (nộp 17/12/2026). Số liệu KL giảm ~10–12% / giảm 4×
  lưu trữ KV là của tác giả công bố; repo này chỉ mô phỏng cơ chế
  partition-mass trên block lịch sử tổng hợp, không chạy LLM nào.
- SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference,
  arXiv:2612.02036 (nộp 01/12/2026). Số liệu +32 điểm retrieval nhờ trừ
  offset / giảm 6,6× ở 2-bit / throughput vLLM ×2,81–3,44 là của tác giả
  công bố; repo này chỉ mô phỏng cơ chế sealed-block/offset/trellis trên
  luồng key tổng hợp, không chạy LLM hay kernel nào.
- PanoViT: Applying Spherical Geometry to Vision Transformers for
  Efficient 360° Panoramic Understanding, arXiv:2612.27824 (nộp
  17/12/2026). Số liệu overlap 81,5% → 1,3% / patch −36,1% là của tác
  giả công bố; repo này chỉ mô phỏng hình học patch/mã vị trí trên mặt
  cầu tổng hợp, không chạy ViT hay ảnh panorama nào.
- DSpruce: Shortlist-Restricted Serial Correction for Parallel Block
  Speculative Decoding, arXiv:2612.25909 (nộp 16/12/2026). Số liệu
  acceptance >12 tại N=256 / tăng tốc 11,4× là của tác giả công bố; repo
  này chỉ mô phỏng cơ chế shortlist/đuôi trên logits tổng hợp, không chạy
  drafter hay LLM nào.
- NuXS: Efficient Execution of Adaptive-Compute MoEs,
  arXiv:2612.27681 (nộp 17/12/2026). Số liệu giảm latency 35,2% /
  34,1–43,6%, loss 0,49 vs 0,90 là của tác giả công bố; repo này chỉ
  mô phỏng cơ chế hiệu chỉnh/lịch trên token tổng hợp, không chạy MoE
  hay kernel nào.
- ToolKV: Turning Tool Waits into Scheduling Opportunities for
  Programmatic Tool-Calling Agents, arXiv:2612.27994 (nộp 17/12/2026).
  Số liệu giảm mean model-serving time 34,1–47,9% so Continuum là của
  tác giả công bố; repo này chỉ mô phỏng cơ chế dự báo/chồng lấp/
  eviction trên luồng job tổng hợp, không chạy vLLM/LMCache hay LLM nào.
- Delta-Softmax Attention: Unbounded Recall with Key-Selective Erasure
  and Constant-Memory Scaling, arXiv:2612.20844 (nộp 13/12/2026, v2
  15/12). Số liệu LongBench v2 54,87% vs 53,28%, thu state 12,0× ở
  0,0 B/tok là của tác giả công bố; repo này chỉ mô phỏng cơ chế
  survival/xóa page trên luồng fact tổng hợp, không chạy LLM nào.
- Not Every Token Deserves Softmax (Attention Routing Kernels, Ark),
  arXiv:2612.06276 (nộp 03/12/2026). Số liệu bộ nhớ ít hơn ~90% /
  25–53% so hybrid, decode 64K nhanh 1,8× GLA hybrid / 3,8×
  FlashAttention-4 là của tác giả công bố; repo này chỉ mô phỏng cơ
  chế định tuyến hai bộ nhớ trên luồng needle/filler tổng hợp, không
  chạy LLM hay kernel nào.
- Beyond Stability: Attention-to-MLP Interaction in Infinite-Depth
  Transformers, arXiv:2612.26055 (nộp 16/12/2026). Kết quả suy giảm
  O(L^-1/2)/O(L^-1), hệ số độc lập giữ tương tác và gate signed
  SiLU/linear thắng sigmoid là của tác giả công bố; repo này chỉ mô
  phỏng cơ chế lúc khởi tạo trên block ngẫu nhiên một token, không
  huấn luyện Transformer nào.
