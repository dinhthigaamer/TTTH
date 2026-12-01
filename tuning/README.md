# Tuning Siêu tham số trên tập `val/` RescueNet

## 1. Phương pháp & Thiết lập
- **Phương pháp:** **Latin Hypercube Sampling (LHS)** kết hợp **Successive Halving (2-Stage Racing)** bằng [tune_hyperparams.py](../tune_hyperparams.py).
- **Chống rò rỉ dữ liệu:** Toàn bộ quá trình tuning chỉ dùng tập `val/` (tuyệt đối không chạm tập `test/`), cố định ngân sách **`max_evals = 200`**, `seed = 42`, `p = 0.10`:
  - **Vòng 1 (Lọc thô):** 16 ứng viên/thuật toán (`cand#0` mặc định + 15 ứng viên LHS trên không gian hỗn hợp liên tục–rời rạc) chạy trên **6 instances `val` `50×50`** (ảnh `10856`, `10857` $\times$ 3 mức pin).
  - **Vòng 2 (Chung kết):** **Top 4** (+ mặc định nếu chưa có mặt) chạy trên **18 instances `val` `50×50` + `100×100`** (ảnh `10858`, `10998`, `11036` $\times$ 6 cấu hình).
- **Metric chọn:** `Hypervolume (HV)` trung bình cho `NSGA-II`, `MO-ACO`, `GA-weighted`; `f_cov_norm` (`risk_ratio`) trung bình cho `GA`, `ACO`. Khả thi 100% (`all_feasible = True`).

## 2. Kết quả Mặc định vs. Sau Tuning (Vòng 2 — 18 instances `val`)

| Thuật toán | Metric | Mặc định (`cand#0`) | Bộ tốt nhất đã chốt | Default $\rightarrow$ Tuned | Cải thiện |
|---|---|---|---|---:|---:|
| **`NSGA-II`** | `HV` | `pop=12, pc=0.85, pm=0.40, block=T, corr=T` | **`cand#5`:** `pop=12, pc=0.885, pm=0.283, block=T, corr=T` | `0.05537` $\rightarrow$ **`0.05622`** | **`+1.53%`** |
| **`MO-ACO`** | `HV` | `A=20, q0=0.70, α=1.0, β=2.0, ρ=0.10, ε=0.50, nb=10` | **`cand#5`:** `A=20, q0=0.930, α=0.546, β=1.878, ρ=0.089, ε=0.677, nb=10` | `0.04594` $\rightarrow$ **`0.04691`** | **`+2.10%`** |
| **`ACO`** | `f_cov%` | `A=20, q0=0.70, α=1.0, β=2.0, ρ=0.10, ε=0.50` | **`cand#12`:** `A=25, q0=0.817, α=1.552, β=3.897, ρ=0.30, ε=0.642` | `26.28%` $\rightarrow$ **`27.30%`** | **`+3.88%`** |
| **`GA-weighted`** | `HV` | `pop=12, pc=0.85, pm=0.40, block=T, corr=T` | **Giữ nguyên mặc định (`cand#0`)** | `0.05263` $\rightarrow$ `0.05263` | `0.00%` |
| **`GA`** | `f_cov%` | `pop=12, pc=0.85, pm=0.40` | **Giữ nguyên mặc định (`cand#0`)** | `33.40%` $\rightarrow$ `33.40%` | `0.00%` |

*(Các tham số thắng cuộc đã được cập nhật làm mặc định trong [aco.py](../aco.py), [ga.py](../ga.py) và lưu chi tiết trong [best_params.json](best_params.json)).*

## 3. Nhận xét độ nhạy chính (Vòng 1)
1. **Đột biến hành lang (`corridor_mut = True`) và lai ghép khối (`block_xover = True`):** 8/8 bộ `NSGA-II` tắt `corridor_mut` đều kẹt cứng ở điểm seed (`HV = 0.03106`); cả 8/8 bộ bật `corridor_mut` đều cải thiện rõ rệt.
2. **Tỉ lệ đột biến `mutation_prob` ở `NSGA-II`:** Giảm `pm` xuống `0.283` giúp bảo toàn cấu trúc đường bay tốt và tăng `HV` trên `100×100` (đồng thời chạy nhanh hơn mặc định `pm = 0.40`).
3. **Ngưỡng khai thác `q0` và `beta` ở nhóm ACO:** Với `MO-ACO`, mọi cấu hình `q0 < 0.70` đều kẹt ở seed; tăng `q0 = 0.930` cho `HV` cao nhất. Với `ACO`, kết hợp `q0` cao (`0.817`) và `beta` lớn (`3.897`) giúp tăng `f_cov` thêm `+3.88%`.

![Stage 2 Winners](tuning_stage2_winners.png)

![Stage 1 Sensitivity](tuning_stage1_sensitivity.png)

## 4. Lệnh chạy Benchmark trên tập `test/` (có checkpoint & chống Sleep)

```powershell
# Đánh giá công bằng cùng số lần đánh giá (200 NFEs, ~25 phút trên 8 luồng)
python benchmark_fair.py --mode evals --max-evals 200 --n-imgs 30 --workers 8 --params-json tuning/best_params.json

# Hoặc đánh giá công bằng cùng thời gian chạy qua đêm (120s/thuật toán/ảnh, ~7.5 giờ trên 4 luồng)
python benchmark_fair.py --mode time --time-limit 120.0 --n-imgs 30 --workers 4 --params-json tuning/best_params.json --out-prefix benchmark_tuned_time120s
```
