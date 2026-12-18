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
python3 -m unittest discover -s tests      # 60 test
python3 benchmarks/bench_tile_delta.py     # ~2 phút, bảng tile-diff
python3 benchmarks/bench_trace_events.py   # ~16 giây, bảng anchor/candidate
python3 benchmarks/bench_ray_lift.py       # ~34 giây, bảng rank-one/multi-head
python3 benchmarks/bench_simplex_flow.py   # ~80 giây, bảng khôi phục posterior simplex
python3 benchmarks/bench_phase_moe.py      # ~100 giây, bảng expert explosion theo pha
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
- `tests/` — 60 test hành vi (12 tile-diff + 10 trace-events + 12 ray-lift
  + 14 simplex-flow + 12 phase-moe).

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
