# Hướng dẫn Quy trình Đánh giá, Thống kê & Tái lập Thực nghiệm (`EVAL_GUIDE.md`)

Tài liệu này tổng hợp toàn bộ quy trình **tuning siêu tham số**, **đánh giá thực nghiệm**, và **kiểm định thống kê** dùng trong báo cáo và bộ slide thuyết trình cuối kỳ (Slide 16–24), kèm giải thích rõ **mục đích tại sao phải thực hiện từng bước** và **lệnh chạy tái lập** trên repo.

---

## 0. Nguyên tắc đánh giá công bằng & Các chỉ số thống kê

### Tại sao phải chuẩn hóa quy trình đánh giá?
- Các thuật toán tham khảo (heuristic đơn giản, GA, ACO, NSGA-II, MO-ACO) có bản chất rất khác nhau (đơn mục tiêu vs. đa mục tiêu, tốc độ lặp khác nhau ~16–80×). Nếu không chuẩn hóa hạ tầng và cách đo, phép so sánh sẽ bị thiên lệch.
- Do đó, toàn bộ hệ thống thực nghiệm tuân thủ **4 nguyên tắc**:
  1. **Chung bộ giải mã sửa ràng buộc (`run_shared_closed` trong `common.py`):** Mọi thuật toán đều giải mã lộ trình qua cùng cơ chế, ép thỏa đồng thời hạn chót $D$ `(C1)`, pin khứ hồi $\eta B_k$ `(C2)` và không trùng ô `(C3)` $\Rightarrow$ **100% lời giải khả thi**.
  2. **Tách biệt hoàn toàn `val/` và `test/`:** Mọi tham số chỉ được tìm và chốt trên tập `val/`, sau đó khóa cứng trước khi chạy trên tập `test/` để tránh rò rỉ dữ liệu (*overfitting* vào bộ kiểm thử).
  3. **Đối chiếu song song 2 trục:** So sánh cả theo **cùng thời gian thực** (*Time Limit*: `120s`, `600s` — phản ánh tính *anytime* thực tế) và theo **cùng số lần gọi đánh giá** (*NFE*: `50, 100, 200, 400, 800` — công bằng về số lần giải mã bất kể phần cứng/hằng số thời gian).
  4. **Kiểm định thống kê phi tham số:** Dùng **Wilcoxon signed-rank test** ghép cặp trên cùng từng instance/seed (thay vì chỉ nhìn trung bình cộng dễ bị ảnh hưởng bởi ngoại lệ).

### Ý nghĩa 4 thước đo chính
| Thước đo | Ý nghĩa | Chiều tối ưu |
|---|---|---|
| $f_{\mathrm{cov}}^{\mathrm{norm}}$ (%) | Tỷ lệ tổng rủi ro $W$ toàn lưới được bao phủ | Càng cao càng tốt ($\uparrow$) |
| $f_{\mathrm{ben}}^{\mathrm{norm}}$ (%) | Mức độ kịp thời hạn khi tiếp cận tập điểm nóng $H$ (top $p=10\%$) | Càng cao càng tốt ($\uparrow$) |
| **Hypervolume (HV)** | Diện tích bị chi phối bởi mặt trận Pareto so với điểm gốc $(0,0)$ — đo **đồng thời chất lượng và độ rộng Pareto** | Càng cao càng tốt ($\uparrow$) |
| **IGD** | Khoảng cách ngược từ mặt trận Pareto của thuật toán tới mặt trận tham chiếu $P^*$ tốt nhất hợp nhất từ mọi thuật toán — đo **độ hội tụ & phủ đều** | Càng nhỏ càng tốt ($\downarrow$) |

---

## 1. Tuning Siêu tham số 3 Vòng trên Tập `val/` (Slide 16–17)

### Mục đích — Tại sao phải làm 3 vòng?
- **Vòng 1 (16 ứng viên LHS trên 6 instances `val` `50×50`):** Quét rộng không gian siêu tham số bằng *Latin Hypercube Sampling* (`cand#0` mặc định + 15 ứng viên) để phát hiện tham số sống còn và phân tích độ nhạy (`tune_hyperparams.py`).
- **Vòng 2 (Top 4 + mặc định trên 18 instances `val` `50×50` & `100×100`):** Dùng *Successive Halving* loại dần cấu hình yếu trên lưới lớn hơn.
- **Vòng 3 (`tune_validate_large.py` — 120 instances `val`):** Theo góp ý kiểm tra độ ổn định trên nhiều dữ liệu hơn trước khi chốt, nhóm mở rộng đánh giá Top-2 + mặc định trên **20 ảnh `val/` $\times$ 6 cấu hình = 120 instances** (`max_evals = 200`, `seed = 42`) và chạy **Wilcoxon ghép cặp với mặc định `#0`**:
  - Chỉ cập nhật tham số mới khi thắng có ý nghĩa thống kê hoặc cải thiện rõ rệt trên 120 `val`; nếu tương đương thì giữ nguyên mặc định (`GA`, `GA-weighted`).

### Kết quả đã khóa trong `tuning/best_params_val120.json`
| Thuật toán | Ứng viên chốt | Metric (`120 val`) | Mặc định `#0` $\rightarrow$ Chốt | Cải thiện | Wilcoxon $p$ vs `#0` |
|---|---|---|---|---:|---:|
| **`ACO`** | `#12` (`A=25, q0=0.817, α=1.552, β=3.897, ρ=0.3, ε=0.642`) | $f_{\mathrm{cov}}$ | `31,157%` $\rightarrow$ **`32,202%`** | **`+3,356%`** | `< 10⁻⁶` (`108W/2T/10L`) |
| **`MO-ACO`** | `#5` (`A=20, q0=0.930, α=0.546, β=1.878, ρ=0.089, ε=0.677`) | HV | `0,06004` $\rightarrow$ **`0,06158`** | **`+2,578%`** | `< 10⁻⁶` (`92W/27T/1L`) |
| **`NSGA-II`** | `#5` (`pop=12, pc=0.885, pm=0.283, block=T, cor=T`) | HV | `0,06576` $\rightarrow$ **`0,06599`** | `+0,358%` | `0,8186` (`62W/1T/57L`) |
| **`GA`** | `#0` (Giữ gốc: `pop=12, pc=0.85, pm=0.40`) | $f_{\mathrm{cov}}$ | `35,271%` (chốt `#0`) | `0%` | `1,0` |
| **`GA-weighted`** | `#0` (Giữ gốc: `pop=12, pc=0.85, pm=0.40, block=T, cor=T`) | HV | `0,06068` (chốt `#0`) | `0%` | `1,0` |

*Phát hiện quan trọng từ phân tích độ nhạy Vòng 1:*
1. **Tắt `corridor_mut` trên `NSGA-II`** khiến **8/8 cấu hình** kẹt cứng ở điểm seed (`HV ≈ 0,03106`) — chứng minh vai trò quyết định của đột biến hành lang dẫn tới điểm nóng $H$.
2. **`q0 < 0,70` trên `MO-ACO`** làm mọi cấu hình không vượt qua hạt giống Pha 1; tăng `q0 = 0,930` mở khóa khả năng khai thác tốt nhất.

### Lệnh chạy tái lập & File liên quan
```powershell
# Vòng 1 + Vòng 2 + biểu đồ độ nhạy (tạo tuning/tuning_stage1*.csv, tuning_stage2*.csv)
python tune_hyperparams.py --workers 8
python plot_tuning_results.py

# Vòng 3 kiểm chứng trên 120 instances val/ (tạo tuning/best_params_val120.json & stage3_val120_*.csv)
python tune_validate_large.py --n-imgs 20 --max-evals 200 --top-k 2 --workers 8
```

---

## 2. Đánh giá chính thức 180 bài Test (Trần 120 giây) & Ghi log hội tụ (Slide 18–20)

### Mục đích — Tại sao chạy tuần tự từng thuật toán và ghi `eval_trace` ra JSONL?
- Trước đây chỉ lưu kết quả cuối, không vẽ được đường cong hội tụ theo thời gian/NFE như chuẩn benchmark tiến hóa.
- Script `eval_logged.py` cho phép:
  1. **Chạy riêng từng thuật toán lần lượt** (`greedy` $\rightarrow$ `NSGA-II` $\rightarrow$ `GA-weighted` $\rightarrow$ `GA` $\rightarrow$ `ACO` $\rightarrow$ `MO-ACO`) cho toàn bộ **30 ảnh `test/` $\times$ 6 cấu hình = 180 instances**, giúp CPU không bị tranh chấp giữa các thuật toán và dễ tạm dừng/chạy tiếp (**resume từ checkpoint JSONL**).
  2. **Ghi `fsync` ngay sau mỗi instance** và lưu trọn vẹn mảng `eval_trace = [[t_s, eval_idx, pareto_points], ...]` (nhờ nâng cấp `aco.py` và `ga.py`).
  3. **Hậu xử lý linh hoạt bằng `analyze_eval_logs.py`:** Chỉ từ 1 lần chạy log duy nhất, có thể cắt bảng so sánh ở **mọi mốc thời gian** (`5s, 10s, 15s, 30s, 60s, 90s, 120s`) và **mọi mốc NFE** (`50, 100, 200, 400`) kèm vẽ biểu đồ mà không bao giờ phải chạy lại.

### Kết quả chính tại `t = 120s` (180 bài test)
- **Khả thi:** `180/180` (`100%`).
- **`NSGA-II` dẫn đầu tuyệt đối:** `HV = 0,052433`, `IGD = 0,001884`, `f_cov = 31,555%`, `f_ben = 15,993%`, trung bình `8,29` nghiệm Pareto / `6.651,8` NFE (vượt mọi đối thủ với `p ≤ 2,56×10⁻⁶`).
- **Tính *anytime*:** Ngay tại `t = 5s`, `NSGA-II` đã đạt `HV = 0,047015` (`30,375% cov`), vượt kết quả cuối `120s` của `MO-ACO` (`0,040518`) và `GA` (`0,037918`).
- **Cắt cùng NFE (`200`, `400`):** `NSGA-II` vẫn đứng đầu cả 6 cấu hình (loại trừ lập luận "NSGA-II thắng chỉ nhờ chạy được nhiều vòng hơn").

### Lệnh chạy tái lập & File dữ liệu
```powershell
# 1. Chạy đánh giá chính thức 180 instances, trần 120s, 6 workers (hỗ trợ tự resume nếu tắt giữa chừng)
python eval_logged.py --time-limit 120.0 --n-imgs 30 --workers 6 --params-json tuning/best_params_val120.json --out-dir eval_logs/test180_time120s

# 2. Cắt bảng & vẽ biểu đồ hội tụ theo Thời gian và NFE
python analyze_eval_logs.py --log-dir eval_logs/test180_time120s --at-times 5 10 15 30 60 90 120 --at-evals 50 100 200 400 800 --plot
```
- Dữ liệu lưu tại: `eval_logs/test180_time120s/*.jsonl`, `run_meta.json`, và `eval_logs/test180_time120s/analysis/` (`summary_time_*.csv`, `summary_evals_*.csv`, `overall_vs_time.csv`, `convergence_*.png`).

---

## 3. Hội tụ dài hạn 600 giây trên lưới lớn `100×100` (Slide 21)

### Mục đích — Tại sao cần thêm thí nghiệm 600s trên ít ảnh hơn?
- Trên lưới `100×100` (10.000 ô, `|H| ≈ 1.000` ô), `MO-ACO` mất thời gian quét lân cận $H$ mỗi bước nên trong 120s chỉ chạy được trung bình ~`198,1` NFE (`100×100`), còn `GA-weighted` vẫn đang tiếp tục đi lên ở cuối `120s`.
- Cần tăng thời gian lên gấp 5 lần (**`600s = 10 phút/instance`**) trên **6 ảnh `100×100_bmedium` đầu tiên (`10778`–`10783`)** để kiểm tra:
  1. `GA-weighted` hoặc `MO-ACO` khi chạy dài hơn có đuổi kịp `NSGA-II` hay không?
  2. Định lượng chính xác khoảng cách thông lượng NFE trên bài toán lớn.

### Kết quả chính tại `t = 600s`
- **`NSGA-II` tiếp tục tăng và giữ ngôi đầu:** `HV = 0,057344`, `IGD = 0,000456` (`p = 0,0312` so với phần còn lại trên cả 6 ảnh).
- **`GA-weighted` bắt kịp `MO-ACO`:** đạt `HV = 0,049729` (`34,106% cov`) so với `0,049666` (`32,473% cov`) của `MO-ACO`.
- **Chênh lệch thông lượng ~80×:** Trong 600s, `NSGA-II` thực hiện `7.595,3` NFE so với `95,3` NFE của `MO-ACO` (nguyên nhân chính là hàm `nearest_uncovered_H` quét tuyến tính ~1.000 ô $H$ ở mỗi bước kiến đi).

### Lệnh chạy tái lập & File dữ liệu
```powershell
python eval_logged.py --time-limit 600.0 --n-imgs 6 --configs 100x100_bmedium --workers 6 --params-json tuning/best_params_val120.json --out-dir eval_logs/deep100_bmedium_600s

python analyze_eval_logs.py --log-dir eval_logs/deep100_bmedium_600s --at-times 10 30 60 120 180 300 450 600 --at-evals 100 200 400 800 1200 --plot
```
- Dữ liệu lưu tại: `eval_logs/deep100_bmedium_600s/` và `eval_logs/deep100_bmedium_600s/analysis/`.

---

## 4. Ba Thí nghiệm Bổ sung Chuyên sâu `S1`, `S2`, `S3` (Slide 22–24)

Toàn bộ được đóng gói trong [run_report_supplements.py](run_report_supplements.py), xuất số liệu vào `eval_logs/report_supplements/`.

### S1 — Kiểm chứng độ ổn định qua 20 Random Seeds (`seeds = 100..119`, Slide 22)
- **Mục đích:** Các thuật toán ngẫu nhiên (`GA`, `ACO`, `NSGA-II`) có thể ăn may ở một `seed = 42` duy nhất. Chạy lặp **20 hạt giống độc lập** (`max_evals = 200`) trên ảnh `#10778` (`50×50_bmedium` và `100×100_bmedium`) để đo độ lệch chuẩn, **IQR**, boxplot phân bố và kiểm định **Wilcoxon** ở cỡ mẫu $N = 20$.
- **Kết quả chính:**
  - `NSGA-II` đạt HV trung bình cao nhất trên cả 2 kích thước: **`0,051491`** (`50×50`) và **`0,121720`** (`100×100`), vượt mọi đối thủ với **`p ≤ 1,32×10⁻⁴`**.
  - **Độ phân tán cực nhỏ (`IQR ≤ 0,00110`):** `IQR` của `NSGA-II` là `0,00092` (`50×50`) và `0,00110` (`100×100`), ổn định hơn gấp **32×** so với `GA` đơn mục tiêu trên `100×100` (`IQR = 0,03605`).

### S2 — Kiểm chứng xung đột 2 mục tiêu & Độ nhạy ngưỡng $p$ (Slide 23)
- **Mục đích:** Chứng minh bằng số liệu thực tế rằng **2 mục tiêu $f_{\mathrm{cov}}$ và $f_{\mathrm{ben}}$ thực sự xung đột** (chứ không phải tối ưu một cái là tự được cái kia), đồng thời kiểm tra xem kết luận `NSGA-II` đứng đầu có bị đổi nếu thay đổi tỷ lệ vùng điểm nóng $p \in \{5\%, 10\%, 20\%\}$ hay không.
- **Cách đo xung đột:** Tính tỷ số đánh giá chéo trên 6 ảnh `test/` đầu tiên (`10778`–`10783`, 2 kích thước $\times$ 3 mức $p$ = **36 trường hợp**):
  - $r_{\mathrm{cov}\to\mathrm{ben}} = \dfrac{f_{\mathrm{ben}}(\text{nghiệm tối ưu } f_{\mathrm{cov}})}{f_{\mathrm{ben}}(\text{nghiệm tối ưu } f_{\mathrm{ben}})}$; nếu $< 95\%$ $\Rightarrow$ hai mục tiêu xung đột thực sự.
- **Kết quả chính:**
  - **34/36 trường hợp** có ít nhất một chiều đánh giá chéo $< 95\%$ (6/6 trên `50×50` ở mọi mức $p$, và 16/18 trên `100×100`).
  - Tại $p = 5\%$, tối ưu đơn $f_{\mathrm{cov}}$ làm mất ~**24–25%** lợi ích kịp thời $f_{\mathrm{ben}}$ ($r_{\mathrm{cov}\to\mathrm{ben}} = 0,7466$ trên `50×50` và `0,7627` trên `100×100`).
  - Thứ hạng thuật toán **bất biến** qua cả 3 mức $p$; mặc định $p = 10\%$ cân bằng tốt giữa độ tập trung cụm nóng và độ phong phú Pareto.

### S3 — Case Study trực quan trên ảnh RescueNet `#10778` (Slide 24)
- **Mục đích:** Tránh chỉ báo cáo con số tổng hợp trừu tượng; giải phẫu trực tiếp 1 bản đồ thực tế (`#10778`, `50×50_bmedium`, `max_evals = 600`) để thấy mặt trận Pareto mang lại lựa chọn chiến thuật gì cho người điều phối UAV.
- **Kết quả (`eval_logs/report_supplements/case_study_10778.json`):**
  - **Nghiệm A ($\max f_{\mathrm{cov}}$):** `24,33% cov / 16,28% ben` (quét dày quanh tâm trạm, phủ `86/250` ô $H$, `317` ô).
  - **Nghiệm Knee C (cân bằng):** `24,28% cov / 17,20% ben` (chỉ đổi `0,05%` độ phủ để tăng `+0,92%` lợi ích sớm, vượt hẳn `GA-weighted`).
  - **Nghiệm B ($\max f_{\mathrm{ben}}$):** `19,21% cov / 23,79% ben` (đánh thẳng 2 cụm nóng $H$ ở rìa bản đồ, phủ tới `131/250` ô $H$, `211` ô).

### Lệnh chạy tái lập
```powershell
python run_report_supplements.py
```

---

## 5. Bảng ánh xạ nhanh Slide $\leftrightarrow$ Script & Dữ liệu trong Repo

| Slide | Nội dung trên Slide | Script thực thi | Dữ liệu / Log kiểm chứng |
|---|---|---|---|
| **Slide 16** (`6.1`) | Cơ chế công bằng & Kết quả Tuning (`120 Val`) | `tune_validate_large.py` | `tuning/best_params_val120.json`, `tuning/stage3_val120_*.csv` |
| **Slide 17** (`6.2`) | Độ nhạy tham số Vòng 1 (16 ứng viên LHS) | `tune_hyperparams.py`, `plot_tuning_results.py` | `tuning/tuning_stage1.csv`, `tuning/tuning_stage1_sensitivity.png` |
| **Slide 18** (`7.1`) | Bảng tổng hợp 180 Test (`120s`) & Wilcoxon | `eval_logged.py`, `analyze_eval_logs.py` | `eval_logs/test180_time120s/analysis/summary_time_120s.csv` |
| **Slide 19–20** (`7.2–7.3`) | Hội tụ theo Thời gian & theo NFE (`100×100`) | `analyze_eval_logs.py` | `eval_logs/test180_time120s/*.jsonl`, `analysis/convergence_*.png` |
| **Slide 21** (`7.4`) | Hội tụ dài hạn `600s` (6 ảnh `100×100`) | `eval_logged.py`, `analyze_eval_logs.py` | `eval_logs/deep100_bmedium_600s/analysis/summary_time_600s.csv` |
| **Slide 22** (`7.5`) | Độ ổn định 20 Random Seeds (`S1`) | `run_report_supplements.py` | `eval_logs/report_supplements/robustness_20seeds_*.csv` |
| **Slide 23** (`7.6`) | Xung đột mục tiêu & Độ nhạy ngưỡng $p$ (`S2`) | `run_report_supplements.py` | `eval_logs/report_supplements/sensitivity_p_*.csv` |
| **Slide 24** (`7.7`) | Phân tích tình huống `#10778` (`S3`) | `run_report_supplements.py` | `eval_logs/report_supplements/case_study_10778.json` |
