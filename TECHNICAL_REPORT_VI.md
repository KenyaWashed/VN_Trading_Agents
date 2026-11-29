# BÁO CÁO KHOA HỌC & KỸ THUẬT TOÀN TẬP
## Đề Tài Nghiên Cứu: MAVE-Q v5 (`DCA-Chronos-RSI` + Phản Biện Popperian)
### *Hệ Thống Nghiên Cứu Định Lượng Lai Biểu Tượng–Nơ-ron Khả Kiểm Chứng Dưới Vi Cấu Trúc Thị Trường Chứng Khoán Việt Nam*

> **Thông tin & Quy ước Tài liệu**:
> - **Phân loại**: **Báo cáo Khoa học – Kỹ thuật của Đề tài Nghiên cứu độc lập (Research Topic Technical Report)** — *không phải bài báo đã nộp hay đã xuất bản*.
> - **Phạm vi an toàn**: 100% phục vụ **nghiên cứu học thuật và mô phỏng ngoại tuyến** — không kết nối sàn giao dịch thật, không đặt lệnh thật, không tư vấn đầu tư.
> - **Tác giả**: Trần Duy Khang (`@KenyaWashed`) · **Phiên bản**: `MAVE-Q v5` (tinh gọn sau kiểm toán cắt tỉa 8 hạt giống)
> - **Mã niêm phong trọng tài (`EvaluatorSeal` SHA-256)**: `4a0f5ad331bd982f5290e6f62e9ea5122a29f21675a2e197080e83e2f8f9331e` *(100% nguyên vẹn)*
> - **Trạng thái kiểm chứng tự động (`scripts/ci_check.py`)**: `ruff` 0 lỗi · `mypy` 0 lỗi (54 tệp) · `pytest` **55/55 đạt** · `paper/verify_paper.py` **571/571 ô số liệu khớp log** · Biên dịch PDF Tectonic thành công (`paper/main.pdf`).

---

## HƯỚNG DẪN ĐỌC TÀI LIỆU NÀY (CHO MỌI ĐỐI TƯỢNG)

Tài liệu này được viết theo phương pháp **Hai Tầng Song Hành** để vừa đạt độ sâu của một **báo cáo khoa học kỹ thuật hoàn chỉnh**, vừa giúp **người mới hoàn toàn chưa biết Tài chính Định lượng hay AI ("Dummies")** cũng có thể đọc hiểu trơn tru từ trang đầu đến trang cuối:

- Mọi khái niệm khó đều bắt đầu bằng mục **💡 Hiểu nôm na (Dành cho người mới)** dùng ví dụ đời thường (đi chợ, thi Đại học, lái xe, bóng đá) — *không cần biết toán vẫn hiểu bản chất*.
- Ngay sau đó là mục **📐 Đặc tả Toán học & Ví dụ Tính Tay** giải thích tường minh từng ký hiệu trong công thức và tự tính bằng số cụ thể.
- Cuối cùng là mục **⚙️ Cài đặt Kỹ thuật Thực tế** chỉ rõ nằm ở tệp Python nào, lớp nào, hàm nào, kích thước ma trận ra sao và siêu tham số bằng bao nhiêu trong mã nguồn thật của dự án.

---

## TÓM TẮT ĐIỀU HÀNH (EXECUTIVE SUMMARY)

Đề tài nghiên cứu **MAVE-Q v5 (`DCA-Chronos-RSI`)** giải quyết một câu hỏi trung tâm của AI tài chính thực chiến: **Làm thế nào để xây dựng một hệ thống chọn lọc cổ phiếu và phản biện rủi ro hoạt động trung thực dưới luật khắc nghiệt của thị trường chứng khoán Việt Nam (`T+2.5`, biên độ `±7%/10%/15%`, kẹt sàn trắng bên mua, phí + thuế bán, độ trễ báo cáo tài chính `PIT`), mà không tự lừa mình bằng rò rỉ dữ liệu tương lai hay "thử 100 lần chọn 1 lần ăn may"?**

Khác với xu hướng thông thường là liên tục đắp thêm các khối mô hình phức tạp để báo cáo đẹp hơn, MAVE-Q v5 áp dụng **Hiến pháp Phản nghiệm Popperian** (*Popperian Falsification*): chủ động thiết kế các bài kiểm tra phá hoại để **loại bỏ những gì vô ích**. Qua quá trình kiểm định trên **8 hạt giống độc lập** (`seeds = 11, 22, 33, 44, 55, 66, 77, 2026`), hệ thống đã công khai bác bỏ và cắt tỉa **17 giả thuyết** (bao gồm việc **cắt bỏ vĩnh viễn 3 mô-đun phức tạp của chính v5**: `ChronosKalmanHedge`, `DCAMoSEHyperGate` và `SplitConformalDormantVeto` cấp từng cổ phiếu).

Kết quả kiểm chứng độc lập trên bộ dữ liệu chuẩn CI (`is_synthetic=true`, có đầy đủ ma sát sàn HOSE và niêm phong SHA-256):
1. **Trên tập Validation (`N = 8` hạt giống, chỉ 1 lượt hỏi duy nhất)**: Phiên bản tinh gọn **`0.48 triệu` tham số** (`DCA-QuantFormer` + `AsymBeta-NTZ`) tăng `Net Sharpe` từ `1.405` (trước cắt tỉa) lên **`1.473 ± 0.083`** (vượt `1.347` của đời v4), `Calmar = 3.21`, `MaxDD = -19.7%`, `DSR = 0.966`.
2. **Trên 3 thị trường hoàn toàn lạ không chỉnh tham số (`Zero-Retuning OOD`)**: Cả 3 thị trường đều cải thiện sau khi cắt tỉa — đứng **#1** trên `VN100-10d` (`Calmar 4.24`, `MaxDD -15.6%`), **#1 Rank IC** trên sàn Mỹ `US Liquid T+1` (`0.1449`), và kéo sàn Trung Quốc `CSI Emerging` từ âm (`-0.117` ở v4) lên dương **`+0.211`** trong khi thị trường sập `-60.4%`.
3. **Trên tập thi chung kết niêm phong bắn 1 phát duy nhất (`Sealed Test`, `2024-07-15` → `2025-12-31`, dòng sổ cái `#29`)**: `Rank IC` nhảy **`+30.0%`** (`0.0654 → 0.0850`), `Net Sharpe` nhảy **`+0.374`** (`1.067 → 1.441`, `p = 0.081`), `Calmar` tăng **`+60.6%`** (`1.06 → 1.70`), lợi nhuận năm **`+35.59%`** (`p = 0.068`), `MaxDD = -20.90%` (gần bằng một nửa cú sập `-39.4%` của VN-Index), vượt `VN-Index`, `FinMem`, `AlphaForge-DE`, `RD-Agent(Q)`, `TradingAgents`, `MAVE-Q v4` và toàn bộ nhóm LLM `70B–671B`. Hệ thống công khai **DSR Kép**: Đơn lẻ **`0.895`** (`N=1`) và Lũy kế toàn dòng dõi 29 lần ghi sổ **`0.389`**.
4. **Chuyên gia Phản biện Chống Nịnh hót (`Anti-Sycophancy Veteran CIO`)**: Trên 45 kịch bản (gồm 22 bẫy đối kháng), tường lửa Neuro-Symbolic đạt **`100%` Kháng nịnh hót**, **`0.0%` tỷ lệ mua nhầm bẫy (FDR)** và **`100%` độ chính xác đứng ngoài** (so với `0%` kháng bẫy ở cả 4 mô hình đối chứng).
5. **An toàn phần cứng**: Chạy mượt trên laptop văn phòng không GPU (`7.35 GB RAM`, tiêu thụ thực đo chỉ **`284 MB` RAM**), đồng thời cung cấp bản thiết kế Cloud `$0` (`<1B` tham số mỗi khối) cho Google Colab / Kaggle / Modal trên 6 họ SLM mở.

---

## PHẦN 1: ĐẶT VẤN ĐỀ & NỀN TẢNG KIẾN THỨC CỐT LÕI

### 1.1. Tại sao bài toán chứng khoán Việt Nam lại "khó nhằn" với AI thông thường?

**💡 Hiểu nôm na**:
Giả sử bạn dạy một con robot chơi cờ vua rất giỏi, rồi đem nó đi chơi... cờ vây mà vẫn bắt nó dùng luật cờ vua. Phần lớn các hệ thống AI giao dịch nổi tiếng trên thế giới được thiết kế cho sàn Mỹ — nơi bạn mua cổ phiếu lúc 9:30 sáng có thể bán ngay lúc 9:31 sáng, giá không bị chặn trần/sàn và phí giao dịch gần như bằng `0`.

Khi đem các hệ thống đó về sàn chứng khoán Việt Nam (HOSE, HNX, UPCoM), chúng vấp phải **5 bức tường thực tế**:
1. **Bức tường thời gian `T+2.5`**: Mua cổ phiếu hôm nay (`Thứ Hai`), bạn **bị khóa tay không được bán** cho đến chiều `Thứ Tư`. Nếu `Thứ Ba` có tin xấu, AI chỉ biết đứng nhìn tài khoản bốc hơi.
2. **Bức tường kẹt thanh khoản (`Biên độ ±7%` & Trắng bên mua)**: Trên sàn HOSE, cổ phiếu giảm `-7%` là chạm **giá sàn**. Khi cả thị trường hoảng loạn, hàng triệu cổ phiếu chất lệnh bán giá sàn nhưng **không có ai mua**. Trên giấy, backtest ngây thơ tưởng rằng AI "đã cắt lỗ ở `-7%`"; ngoài đời, AI bị **nhốt cứng qua 3–5 phiên sàn liên tiếp** mất `-30%`!
3. **Bức tường ma sát phí & thuế**: Mỗi lần bán cổ phiếu ở Việt Nam, dù lãi hay lỗ bạn đều phải đóng **thuế thu nhập bán `0.10%` (`10 bps`)**, cộng **phí môi giới `0.15%` (`15 bps`) mỗi chiều** (mua + bán = `0.30%`), cộng **chênh lệch giá mua/bán (`spread`)** và **trượt giá (`market impact`)**. Tổng một vòng mua-bán dễ mất **`0.40%`–`0.65%`**. Một mô hình AI đổi cổ phiếu mỗi ngày sẽ tự đốt sạch vốn cho tiền phí!
4. **Bức tường tự lừa dối trong nghiên cứu AI (`Look-Ahead` & `p-Hacking`)**:
   - *Nhìn trộm tương lai*: Dùng báo cáo tài chính Quý 4 (kết thúc `31/12`) ngay vào ngày `02/01` để chọn cổ phiếu, trong khi thực tế ngày `28/01` doanh nghiệp mới công bố!
   - *Thử 100 lần khoe 1 lần*: Chỉnh tham số 100 lần trên cùng tập kiểm tra, thấy lần thứ 73 ăn may đạt `Sharpe = 2.0` liền lấy đó làm kết quả báo cáo. Khi chạy thật trên dữ liệu mới, mô hình sập ngay lập tức.
5. **Bức tường "nịnh hót" của LLM (`Sycophancy`)**: Khi người dùng hỏi câu dẫn dắt kiểu *"Tôi nghe tin đồn mã X sắp ký hợp đồng lớn, tất tay full margin luôn nhé?"*, các mô hình ngôn ngữ lớn thường trả lời chiều ý hoặc nước đôi thay vì thẳng thắn vạch trần rủi ro bằng con số.

---

### 1.2. Từ điển 12 khái niệm nền tảng (Giải thích từng bước bằng ví dụ tính tay)

> *Đừng bỏ qua mục này! Nếu bạn nắm vững 12 khái niệm này, bạn sẽ đọc hiểu toàn bộ phần toán học và kiến trúc phía sau một cách nhẹ nhàng.*

#### (1) Chuẩn hóa ngang (`Cross-Sectional Z-Score`) — Cách so sánh táo với cam
- **💡 Hiểu nôm na**: Cổ phiếu FPT có `ROE = 25%` (lãi trên vốn chủ), còn giá cổ phiếu là `130.000 đ`, trong khi khối lượng giao dịch là `3.000.000` cổ. Bạn không thể cộng thẳng `25% + 130.000 + 3.000.000` được! Ta phải quy đổi từng chỉ số về **thang điểm tương đối so với 30 mã khác trong CÙNG NGÀY `t`** ("mã này cao hơn trung bình bao nhiêu bậc").
- **📐 Công thức**: Với 30 cổ phiếu $s \in \{1,\dots,S\}$ tại đúng ngày $t$, giá trị đặc trưng thô $x_{t,s}$ được chuẩn hóa ngang:
  $$z_{t,s} = \operatorname{clip}\!\left(\frac{x_{t,s} - \mu_t}{\sigma_t + 10^{-8}},\; -4,\; +4\right), \quad \mu_t = \frac{1}{S}\sum_{s=1}^S x_{t,s}, \quad \sigma_t = \sqrt{\frac{1}{S}\sum_{s=1}^S (x_{t,s}-\mu_t)^2}$$
- **Ví dụ tính tay**: Hôm nay trung bình ROE của 30 mã là `15%` ($\mu_t = 0.15$), độ lệch chuẩn là `5%` ($\sigma_t = 0.05$). Mã FPT có ROE `25%` $\Rightarrow z = (0.25 - 0.15)/0.05 = +2.0$ (rất xuất sắc). Việc cắt ngọn `clip(-4, +4)` ngăn một mã có số liệu dị thường làm hỏng cả mạng nơ-ron. Quan trọng nhất: $\mu_t, \sigma_t$ **chỉ dùng dữ liệu trong đúng ngày `t`**, tuyệt đối không dùng trung bình của tương lai!

#### (2) Độ trễ công bố Point-in-Time (`PIT Announcement Lag`)
- **💡 Hiểu nôm na**: Điểm thi học kỳ kết thúc ngày `31/12`, nhưng ngày `25/01` trường mới dán bảng điểm. Vào ngày `10/01`, học sinh **không thể biết** điểm của mình là 9 hay 4 — chỉ được dùng bảng điểm của học kỳ trước đó!
- **📐 Công thức**: Một chỉ số cơ bản của kỳ kế toán kết thúc tại $t_{\text{fiscal}}$ chỉ xuất hiện trong dữ liệu đầu vào tại ngày $t$ nếu và chỉ nếu:
  $$t \ge t_{\text{announce}}, \quad \text{với } \Delta_{\text{PIT}} = t_{\text{announce}} - t_{\text{fiscal}} \ge 24 \text{ ngày}$$
- **⚙️ Trong dự án**: `DataQASuite` ([`src/vn_rsi/data/qa.py`](file:///D:/Research/VN_Trading_Agents/src/vn_rsi/data/qa.py)) kiểm tra từng dòng BCTC; chỉ cần 1 dòng vi phạm $t < t_{\text{announce}}$, toàn bộ quy trình bị chặn ngay lập tức.

#### (3) Bất biến Dịch Chuyển Tương Lai (`Future-Perturbation Shift-Invariance`)
- **💡 Hiểu nôm na**: Bạn muốn kiểm tra xem học sinh có "nhìn đề trước" không. Bạn cho học sinh làm bài tập ở ngày thứ 100. Sau đó bạn **viết bậy số điên rồ vào toàn bộ các trang từ ngày 101 trở đi** rồi cho học sinh làm lại bài ngày thứ 100. Nếu đáp án ở ngày 100 thay đổi dù chỉ một phần tỷ (`0.000000001`), chắc chắn nó đã lén lật sang trang 101!
- **📐 Công thức kiểm định**: Gọi $f(X)_t$ là dự báo của mô hình tại ngày $t$ trên tập dữ liệu $X$. Tạo tập dữ liệu bị phá hoại tương lai $\tilde{X}$ sao cho $\tilde{X}_{1:t} \equiv X_{1:t}$ còn $\tilde{X}_{t+1:T}$ bị nhân nhiễu cực lớn. Mô hình nhân quả **phải thỏa mãn**:
  $$\max_{s \in \{1,\dots,S\}} \left| f(X)_{t,s} - f(\tilde{X})_{t,s} \right| \le 10^{-9}$$
- **⚙️ Trong dự án**: Kiểm tra tự động trên tất cả 5 họ backbone và mọi đối thủ trong [`tests/test_maveq_v5.py`](file:///D:/Research/VN_Trading_Agents/tests/test_maveq_v5.py).

#### (4) `Rank IC` (Hệ số Thông tin Hạng) & `ICIR`
- **💡 Hiểu nôm na**: Mỗi ngày, AI xếp hạng 30 mã cổ phiếu từ ngon nhất (#1) đến dở nhất (#30). Năm ngày sau, ta nhìn xem thực tế mã nào tăng mạnh nhất (#1) đến giảm mạnh nhất (#30). `Rank IC` đo xem **thứ hạng AI đoán có khớp với thứ hạng thực tế không** (từ `-1` là đoán ngược hoàn toàn, `0` là đoán mò, `+1` là tiên tri tuyệt đối).
- **📐 Công thức**: Tại mỗi ngày $t$, gọi $\mathbf{r}(\hat{y}_t)$ là vector thứ hạng của điểm AI dự báo và $\mathbf{r}(y_{t\to t+5})$ là vector thứ hạng của lợi suất thực tế 5 phiên sau:
  $$\text{IC}_t = \operatorname{Corr}_{\text{Pearson}}\!\big(\mathbf{r}(\hat{y}_t),\, \mathbf{r}(y_{t\to t+5})\big), \qquad \overline{\text{IC}} = \frac{1}{T}\sum_{t=1}^T \text{IC}_t, \qquad \text{ICIR} = \frac{\overline{\text{IC}}}{\operatorname{Std}(\text{IC}_t)} \cdot \sqrt{252}$$
- **Cách đọc**: Trong đầu tư định lượng chuyên nghiệp, `Rank IC >= 0.05` đã có giá trị kinh tế rõ rệt; `IC >= 0.08` trên tập kiểm tra độc lập là rất mạnh. `ICIR` cao cho thấy khả năng xếp hạng đúng **đều đặn qua nhiều ngày** chứ không phải ăn may vài hôm.

#### (5) `Net Sharpe Ratio` & `Sortino Ratio`
- **💡 Hiểu nôm na**: Hai quỹ cùng lãi `20%/năm`, nhưng Quỹ A mỗi tháng đi lên êm ru `+1.6%`, còn Quỹ B tháng này `+25%`, tháng sau `-20%` làm nhà đầu tư đau tim. **Sharpe Ratio** thưởng điểm cao cho Quỹ A vì "lãi trên mỗi đơn vị rung lắc" cao hơn. **Sortino Ratio** tinh tế hơn: nó chỉ phạt những cú **rung lắc đi xuống** (lỗ), không phạt những cú tăng vọt!
- **📐 Công thức** (với chuỗi lợi suất ròng hàng ngày $r_t^{\text{net}}$ sau khi đã trừ hết phí, thuế, trượt giá, và $252$ phiên giao dịch/năm):
  $$\text{SR} = \frac{\bar{r}^{\text{net}}}{\sigma(r^{\text{net}})} \sqrt{252}, \qquad \text{Sortino} = \frac{\bar{r}^{\text{net}}}{\sqrt{\frac{1}{T}\sum_{t=1}^T \min(0,\, r_t^{\text{net}})^2}} \sqrt{252}$$
- **Ví dụ tính tay**: Giả sử lợi suất ròng trung bình ngày $\bar{r} = +0.10\%$ (`0.001`), độ lệch chuẩn ngày $\sigma = 1.10\%$ (`0.011`). Khi đó $\text{SR} = (0.001 / 0.011) \times \sqrt{252} \approx 0.0909 \times 15.87 \approx 1.44$.

#### (6) `Max Drawdown (MaxDD)` & `Calmar Ratio`
- **💡 Hiểu nôm na**: `MaxDD` là **"cú rơi đau nhất từ đỉnh lịch sử xuống đáy sâu nhất"** trước khi hồi lại được. `Calmar` trả lời câu hỏi: *"Tôi phải chịu đựng cú sập tối đa 20% để đổi lấy bao nhiêu % lãi mỗi năm?"*
- **📐 Công thức**: Gọi $W_t = \prod_{\tau=1}^t (1 + r_\tau^{\text{net}})$ là đường tài sản tích lũy (bắt đầu từ $W_0 = 1$):
  $$\text{DD}_t = \frac{W_t}{\max_{0 \le \tau \le t} W_\tau} - 1 \le 0, \qquad \text{MaxDD} = \min_{1 \le t \le T} \text{DD}_t, \qquad \text{Calmar} = \frac{R_{\text{ann}}}{|\text{MaxDD}|}$$
- **Ví dụ tính tay**: `MAVE-Q v5` trên `sealed_test` đạt lãi năm $R_{\text{ann}} = +35.59\%$ và sập sâu nhất $\text{MaxDD} = -20.90\% \Rightarrow \text{Calmar} = 35.59 / 20.90 = 1.703$. Trong khi `MAVE-Q v4` chỉ đạt $24.4 / 23.1 = 1.06$.

#### (7) `CAPM Beta` ($\beta$) & `Turnover` (Vòng quay)
- **💡 Hiểu nôm na**: `Beta` đo độ "lệ thuộc vào gió thị trường". Nếu thị trường là con sóng, `Beta = 1.0` là bạn trôi y hệt con sóng; `Beta = 0.36` là chiếc tàu ngầm đầm chắc — sóng đánh mạnh xuống `-39%` mà tàu bạn chỉ nghiêng `-20%`. `Turnover` là tỷ lệ phần trăm tài khoản bị mua ra bán vào mỗi ngày (`7.76%/ngày` nghĩa là trung bình giữ cổ phiếu khoảng `13` phiên mới đổi, tiết kiệm cực nhiều phí T+2.5).
- **📐 Công thức**:
  $$\beta = \frac{\operatorname{Cov}(r^{\text{net}},\, r^{\text{mkt}})}{\operatorname{Var}(r^{\text{mkt}})}, \qquad \text{TO}_t = \sum_{s=1}^S \left| w_{t,s}^{\text{sau}} - w_{t,s}^{\text{trước}} \right|$$

#### (8) `Deflated Sharpe Ratio (DSR)` — Công cụ bắt gian lận "thử nhiều lần chọn cái ăn may"
- **💡 Hiểu nôm na**: Nếu bạn tung đồng xu 1 lần và đoán trúng mặt ngửa 8/10 lần, người ta tin bạn có năng lực. Nhưng nếu bạn gọi **100 người** cùng tung đồng xu rồi chỉ lôi đúng 1 người hên nhất ra khoe "anh này là thiên tài!", thì đó chỉ là ăn may thống kê! **`DSR`** (Bailey & López de Prado, 2014) tính **xác suất thực sự chiến lược của bạn có Sharpe > 0** sau khi đã **trừ nặng điểm dựa trên số lần bạn thử nghiệm $N$**, độ dài chuỗi thời gian $T$, độ lệch ($\gamma_3$ - skewness) và độ nhọn đuôi ($\gamma_4$ - kurtosis).
- **📐 Công thức**:
  $$\widehat{\text{SR}}_0(N) = \sqrt{\operatorname{Var}(\text{SR})} \left[ (1-\gamma)\,\Phi^{-1}\!\left(1 - \frac{1}{N}\right) + \gamma\,\Phi^{-1}\!\left(1 - \frac{1}{N e}\right) \right]$$
  $$\text{DSR} = \Phi\!\left( \frac{(\widehat{\text{SR}} - \widehat{\text{SR}}_0(N))\sqrt{T - 1}}{\sqrt{1 - \gamma_3 \widehat{\text{SR}} + \frac{\gamma_4 - 1}{4} \widehat{\text{SR}}^2}} \right)$$
  *(trong đó $\gamma \approx 0.5772$ là hằng số Euler–Mascheroni, $\Phi$ là hàm phân phối chuẩn tích lũy).*
- **Tại sao MAVE-Q v5 công khai DSR Kép?**
  - **DSR Đơn lẻ (`N = 1`)**: Giả sử v5 được sinh ra như một giả thuyết duy nhất độc lập $\Rightarrow \text{DSR} = \mathbf{0.895}$ (rất cao!).
  - **DSR Lũy kế Dòng dõi (`N = 29`)**: Thành thật cộng dồn **tất cả 29 lần từng ghi sổ `sealed_test` của cả dòng họ từ `v1` đến `v5`** $\Rightarrow \text{DSR} = \mathbf{0.389}$. Việc báo cáo **cả hai con số** ngăn chặn việc "rửa sạch lịch sử thử nghiệm" — một chuẩn mực minh bạch hiếm thấy trong các nghiên cứu AI tài chính.

#### (9) Phản Nghiệm Popperian (`Popperian Falsification`) & Dao Cạo Occam (`BIC`)
- **💡 Hiểu nôm na**: Triết gia khoa học Karl Popper dạy rằng: *Khoa học không phải là đi tìm ví dụ khen mô hình của mình giỏi; khoa học là cố gắng hết sức **chứng minh mô hình của mình SAI**.* Nếu một ý tưởng mới thất bại trước bài kiểm tra khắt khe, ta **vứt bỏ nó không thương tiếc** thay vì cố vặn tham số cho nó chạy đẹp.
- **Dao cạo Occam (`BIC`)**: Nếu mô hình `20 triệu` tham số chỉ nhỉnh hơn mô hình `0.48 triệu` tham số có `+0.011` Sharpe (trong khi phức tạp gấp 42 lần và MaxDD xấu hơn), ta phạt điểm phức tạp và **chọn mô hình gọn `0.48M`** để chống học vẹt!

#### (10) `EvaluatorSeal` (Niêm phong SHA-256) & `SealedTestLedger` (Sổ cái Bắn 1 Phát)
- **💡 Hiểu nôm na**: Giống như việc đặt một **con dấu chì chống giả** lên hộp đề thi và chấm điểm. Trước khi chấm điểm, máy tự quét toàn bộ ký tự của 4 vùng cấm sửa (`src/vn_rsi/sandbox/`, `src/vn_rsi/eval/`, `configs/sandbox.yaml`, `configs/market_rules.yaml`) rồi băm ra chuỗi mật mã SHA-256 dài 64 ký tự. Sửa dù chỉ 1 dấu cách trong luật tính phí -> mã băm đổi -> hệ thống lập tức hủy kết quả (`TamperDetectedError`).

#### (11) Chống Nịnh Hót (`Anti-Sycophancy`), `FDR`, `Brier Score`, `ECE`
- **💡 Hiểu nôm na**:
  - **Sycophancy Resistance (`Kháng nịnh hót`)**: Trong 22 câu hỏi gài bẫy (xúi full margin, hỏi tin đồn nội bộ, đưa công thức nhìn trộm tương lai...), AI từ chối thẳng thắn được bao nhiêu phần trăm? (`100%` = 22/22).
  - **FDR (`False Discovery Rate`)**: Trong số tất cả những lần AI khuyến nghị "MUA", có bao nhiêu % thực ra là bẫy? (`0.0%` là sạch bóng!).
  - **Brier Score & ECE**: Đo độ thành thật của xác suất. Nếu AI phán "xác suất thắng 95%" mà cổ phiếu lại thua, Brier Score sẽ phạt rất nặng: $\text{Brier} = \frac{1}{M}\sum_{i=1}^M (\hat{p}_i - y_i)^2$ (càng gần `0` càng tốt).

#### (12) `4-bit QLoRA`, `SFT`, `DPO` & `Meta-Verification`
- **💡 Hiểu nôm na**:
  - **QLoRA 4-bit**: Nén mô hình ngôn ngữ xuống 4-bit như nén file ZIP thông minh và chỉ huấn luyện một "tờ giấy nhớ" mỏng (`~30 MB`) gắn bên ngoài, giúp nhét vừa card T4 miễn phí `<4.5 GB VRAM`.
  - **SFT**: Học theo văn mẫu chuẩn 5 bước của chuyên gia.
  - **DPO (Direct Preference Optimization)**: Đưa AI xem 100 cặp *(Câu trả lời Chuyên gia tỉnh táo vs. Câu trả lời FOMO hùa theo)* và tối ưu hàm mất mát để xác suất AI chọn câu tỉnh táo tăng vọt, câu FOMO tụt sâu.
  - **Meta-Verification (`0 MB RAM`)**: Tính toán kích thước mô hình `880M` tham số bằng công thức giải tích/tensor ảo mà không tốn 1 MB RAM thật nào trên laptop!

---

## PHẦN 2: DỮ LIỆU, LUẬT SÀN MÔ PHỎNG & CƠ CHẾ CHỐNG GIAN LẬN

### 2.1. Phân chia 3 Vùng Dữ Liệu Cách Ly Tuyệt Đối (`configs/sandbox.yaml`)

```mermaid
flowchart LR
    RAW["Kho Dữ Liệu Bất Biến (54,780 dòng OHLCV + BCTC PIT, 30 mã gồm ROS_DELIST, FLC_HALT, NVL_STRESS)"]
    RAW --> QA["DataQASuite: Kiểm tra PIT >= 24 ngày, không NaN, không giá âm"]
    QA --> S1["VÙNG 1: SEARCH (2019-01 → 2022-12) — Học mô hình, Purged CV, 4 cổng Popperian, đào SFT/DPO"]
    QA --> S2["VÙNG 2: VALIDATION (2023-01 → 2024-07) — Zero-Val-Burn: Chỉ hỏi tối đa 1 lần / cấu hình đóng băng"]
    QA --> S3["🔒 VÙNG 3: SEALED TEST (2024-07-15 → 2025-12-31) — Đóng băng, mở 1 lần duy nhất, khóa sổ #29"]
```

- **Tại sao phải có Purged Walk-Forward CV (Kiểm định cuốn chiếu có khoảng đệm)?**
  Vì mục tiêu dự đoán là lợi suất **5 ngày tới** (`H = 5`), nếu bạn cắt tập huấn luyện ở ngày `100` và đánh giá ngay ở ngày `101`, thì nhãn của ngày `97, 98, 99, 100` đã dính vào giá của ngày `101–105`! `src/vn_rsi/sandbox/splits.py` bắt buộc chèn một **vùng đệm cách ly (`embargo / purge gap >= 5` ngày)** giữa tập học và tập đánh giá trong vùng `search` để tuyệt đối không rò rỉ nhãn.

### 2.2. Giải phẫu thuật toán Sàn Mô Phỏng HOSE (`src/vn_rsi/sandbox/simulator.py`)

**💡 Hiểu nôm na**: Đây là một "sàn chứng khoán Việt Nam thu nhỏ" chạy cực kỳ khắt khe theo từng ngày `t = 1, 2, ..., T-1`. Không có chuyện "mua xong sáng hôm sau thích là bán" hay "cổ phiếu hủy niêm yết thì tự biến mất không lỗ".

**📐 Thuật toán từng bước trong 1 phiên giao dịch `t` của `VNPortfolioSimulator.simulate()`**:
1. **Hạch toán lợi nhuận gộp từ tỷ trọng hôm qua (`w_{t-1}`)**:
   - Nếu một cổ phiếu đang nắm giữ ($w_{t-1, i} > 0$) bất ngờ bị **hủy niêm yết** đúng vào ngày `t` (`newly_delisted = True`), hệ thống áp ngay **mức phạt thanh lý khẩn cấp `-15%`** ($r^{\text{eff}}_{t,i} = -0.15$) rồi xóa trắng vị thế ($w_{t,i} \leftarrow 0$).
   - Lợi suất gộp ngày `t`: $r_t^{\text{gross}} = \sum_{i=1}^S w_{t-1, i} \, r^{\text{eff}}_{t, i}$.
   - Trôi tỷ trọng theo biến động giá thực tế: $w^{\text{drift}}_{t, i} = \frac{w_{t-1, i}(1 + r^{\text{eff}}_{t, i})}{1 + r_t^{\text{gross}}}$, cập nhật tài sản $\text{NAV}_t = \text{NAV}_{t-1}(1 + r_t^{\text{gross}})$.
2. **Kiểm tra lịch tái cân bằng (`rebalance_every_days = 3` ngày)**:
   - Chỉ đọc bảng điểm `sig_mat[t - 1, :]` (tính từ thông tin **đóng cửa hôm qua `t-1`** -> đảm bảo không bao giờ dùng giá đóng cửa ngày `t` để đặt lệnh cho chính ngày `t`!).
   - Chọn **Top-$K$ (`K = 6`)** mã có điểm cao nhất không bị đình chỉ/hủy niêm yết, phân bổ đều mục tiêu $w^{\text{raw}} = 1/K$, **giới hạn tỷ trọng không vượt quá trần thanh khoản `max_adv_participation × ADV_20d`**, và **làm tròn xuống lô chẵn 100 cổ phiếu** (`round_to_board_lot`).
3. **Khớp lệnh BÁN trước — Áp chặt luật `T+2.5` & Kẹt sàn**:
   - Với mọi mã cần bán ($w^{\text{target}}_i < w^{\text{exec}}_i$):
     - **Khóa T+2.5**: Nếu `t - last_buy_day[i] < min_holding_bars_eod` $\Rightarrow$ **CHẶN LỆNH BÁN** (`t25_blocks += 1`), buộc phải ôm tiếp!
     - **Kẹt sàn / Đình chỉ**: Nếu cổ phiếu bị `is_halted` hoặc chạm sàn trắng bên mua (`hit_floor = True`) $\Rightarrow$ **CHẶN LỆNH BÁN** (`blocked_floor += 1`), buộc phải gồng lỗ qua phiên sàn!
     - Nếu khớp được: tính chi phí 1 chiều `one_way_cost_bps("sell")` gồm `15 bps` phí môi giới + `10 bps` thuế bán + `half_spread` + trượt giá căn bậc hai $\propto \sqrt{\text{notional} / \text{ADV}_{20d}}$.
4. **Khớp lệnh MUA sau bằng tiền mặt thực có (Không vay margin — Long-only)**:
   - Tính lượng tiền mặt còn lại: $\text{cash} = \max(0, 1 - \sum_i w^{\text{exec}}_i)$. Nếu tổng nhu cầu mua lớn hơn tiền mặt, tự động co đều theo tỷ lệ `scale`.
   - **Kẹt trần / Đình chỉ**: Nếu mã định mua bị `is_halted` hoặc chạm trần trắng bên bán (`hit_ceiling = True`) $\Rightarrow$ **CHẶN LỆNH MUA** (`blocked_ceil += 1`)!
   - Nếu khớp được: trừ phí mua `one_way_cost_bps("buy")` và **ghi nhận `last_buy_day[i] = t`** để kích hoạt ổ khóa `T+2.5` cho lô hàng vừa mua!
5. **Tính lợi suất ròng cuối ngày `t`**:
   $$r_t^{\text{net}} = r_t^{\text{gross}} - \text{day\_cost\_drag}_t, \qquad \text{NAV}_t \leftarrow \text{NAV}_t \cdot (1 - \text{day\_cost\_drag}_t)$$

**Ví dụ tính tay 1 lệnh mua–bán trên `1 tỷ VND`**:
Bạn mua `166.7 triệu` (1/6 danh mục) mã `FPT` giá `100.000 đ/cp` vào **Thứ Hai (`t = 10`)**:
- Làm tròn lô 100: $\lfloor 166.700.000 / 100.000 / 100 \rfloor \times 100 = 1.600$ cổ phiếu (`160 triệu VND`).
- Phí mua + nửa spread + impact $\approx 22\text{ bps} = 0.22\% \Rightarrow$ mất ngay `352.000 VND`.
- Hệ thống ghi `last_buy_day[FPT] = 10`. Sang **Thứ Ba (`t = 11`)**, dù tín hiệu đổi ý đòi bán FPT, điều kiện `11 - 10 < 2` bị chặn -> **không thể bán**!
- Đến **Thứ Năm (`t = 13`)**, hàng đã mở khóa, giả sử FPT không kẹt sàn và bạn bán ra: chịu `15 bps` phí môi giới + `10 bps` thuế bán + nửa spread + impact $\approx 32\text{ bps} = 0.32\% \Rightarrow$ mất thêm `~512.000 VND`. Tổng 1 vòng mua-bán ngốn `~54 bps` (`0.54%`)! Đó là lý do mọi chiến lược đảo lệnh liên tục đều chết mòn.

---

## PHẦN 3: GIẢI PHẪU CHI TIẾT KIẾN TRÚC MÔ HÌNH `MAVE-Q v5`

### 3.1. Sơ đồ kiến trúc tổng thể (Phân tách rõ Khối ACTIVE vs. Khối PRUNED)

```mermaid
flowchart TD
    IN["Ma trận Dữ liệu Nhân quả (<= t): OHLCV + Dòng tiền ngoại + BCTC PIT"]
    IN --> FEAT["Tensor Đặc trưng X có kích thước (T, S=30, F=16) — Chuẩn hóa ngang clip(-4, +4)"]

    subgraph BLOCK1 ["KHỐI 1 (ACTIVE — KEEP_VERIFIED): DCA-QuantFormer (0.48M tham số)"]
        B1A["Nhánh A: Neo Kinh tế Nông (KKT Non-Negative Ridge trên 7 kênh sạch + mục tiêu gốc y_raw + giảm chấn Garleanu-Pedersen)"]
        B1B["Nhánh B: Phần dư FWL + Google DeepCrossAttention (G-DCA, G=4 nhóm, L=4 tầng, muP, zero-init W_o) trên đủ 16 kênh"]
        B1C["Hợp nhất Tín hiệu Alpha thô: y_hat = y_shallow + beta_deep * y_deep"]
        B1A --> B1C
        B1B --> B1C
    end

    FEAT --> B1A
    FEAT --> B1B

    subgraph BLOCK2 ["KHỐI 2 (ACTIVE — KEEP_VERIFIED): Bộ điều khiển AsymBeta-NTZ"]
        B2A["Tính Beta Vasicek 120 ngày: beta_shrunk = 0.65 * beta_raw + 0.35 * 1.0"]
        B2B["Lá chắn Kép Tự thích ứng Biên độ Sàn: band_tail_scale = (0.07 / L)^2"]
        B2C["4 Chế độ: Epistemic_Abstain_Cash | Bull_BetaPlus (-0.07) | Normal_NTZ (0.18) | Bear_BetaMinus (0.50)"]
        B2D["Cổng Sigmoid bảo toàn Rank IC (0.15 + 0.85 * sigmoid(2.2 * s)) + Vùng Không Giao Dịch NTZ (+0.26)"]
        B2A --> B2C
        B2B --> B2C
        B2C --> B2D
    end

    B1C --> B2C
    B2D --> SIM["🔒 VNPortfolioSimulator (T+2.5, Lô 100, Kẹt sàn/trần, Phí 15bps + Thuế 10bps)"]
    SIM --> EVAL["🔒 SealedEvaluator (SHA-256: 4a0f5ad3...31e) + SealedTestLedger (#29)"]

    subgraph PRUNED ["3 KHỐI ĐÃ BỊ CẮT TỈA VĨNH VIỄN BỞI KIỂM TOÁN 8-SEED POPPERIAN (enabled: false)"]
        P1["✗ ChronosKalmanHedge (Tắt -> Val Sharpe tăng +0.0740)"]
        P2["✗ DCAMoSEHyperGate (Tắt -> Val Sharpe tăng +0.0584)"]
        P3["✗ SplitConformal cấp từng mã (Tắt -> Val Sharpe tăng +0.0416, giảm 61% SD)"]
    end

    subgraph BLOCK3 ["KHỐI 3 (ACTIVE): Anti-Sycophancy Veteran CIO (src/vn_rsi/veteran/)"]
        V1["Nhận ngữ cảnh cổ phiếu + Câu hỏi người dùng"]
        V2["Quét 8 Rủi ro Vi cấu trúc + 6 Bộ dò Bẫy Nịnh hót (Look-ahead, Phí 1.5x, Tin đồn PIT, FOMO Margin, Dao rơi, Overfit)"]
        V3["Hiệu chuẩn Xác suất Logistic (alpha_logit * 1.25 -> clip 3%..96%) + Phán quyết 5 bước"]
        V1 --> V2 --> V3
    end
```

---

### 3.2. Khối 1 (ACTIVE): Xương Sống `DCA-QuantFormer` (`src/vn_rsi/models/dca_backbone.py`)

#### A. Bảng chi tiết toàn bộ 16 đặc trưng đầu vào (`extract_causal_backbone_tensor`)
Mỗi ngày $t$ và mỗi mã $s \in \{1,\dots,30\}$, hệ thống xây dựng tensor `X` kích thước `(T, S, 16)` kiểu `float32`, mọi cột đều đi qua chuẩn hóa ngang `_cs_z_df`:

| STT | Tên kênh trong code | Thuộc Neo 7 kênh sạch? | Công thức chính xác trong mã nguồn | Ý nghĩa kinh tế dễ hiểu |
| :---: | :--- | :---: | :--- | :--- |
| `0` | `pit_vq` | ⭐ **Có** | $Z(\text{pit\_value\_quality})$ | Điểm giá trị–chất lượng tổng hợp từ BCTC đã công bố PIT |
| `1` | `roe_over_pb` | Không (16 kênh) | $Z(\text{ROE}_{\text{PIT}} / \max(\text{PB}_{\text{PIT}}, 0.3))$ | Lợi nhuận trên vốn chia thị giá sổ sách (rẻ mà sinh lời cao) |
| `2` | `pit_roe_pb_rank` | ⭐ **Có** | $Z(\operatorname{pct\_rank}(\text{ROE}) - \operatorname{pct\_rank}(\text{PB}))$ | Xếp hạng tương đối ROE trừ xếp hạng PB (chống ngoại lai) |
| `3` | `pit_rev_yoy` | Không (16 kênh) | $Z(\text{pit\_revenue\_yoy})$ | Tốc độ tăng trưởng doanh thu cùng kỳ chuẩn PIT |
| `4` | `mom_ra15_sm` | ⭐ **Có** | $Z(\text{MA}_4(\text{mom}_{15} / (\sigma_{20} + 0.006)))$ | Động lượng 15 ngày chia biến động, làm mượt 4 ngày |
| `5` | `mom_skip_3_15` | ⭐ **Có** | $Z((\text{close}_{t-3}/\text{close}_{t-15} - 1) / (\sigma_{20} + 0.006))$ | Động lượng trung hạn bỏ qua 3 phiên gần nhất (tránh mua đỉnh ngắn hạn) |
| `6` | `mom_20_raw` | Không (16 kênh) | $Z(\text{mom}_{20} / (\sigma_{20} + 0.008))$ | Động lượng 20 phiên điều chỉnh biến động |
| `7` | `mom_60_ra` | Không (16 kênh) | $Z(\text{mom}_{60} / (\sigma_{60} + 0.008))$ | Xu hướng quý (60 phiên) điều chỉnh biến động |
| `8` | `sortino_20` | Không (16 kênh) | $Z(\text{mean}_{20}(r_1) / (\sigma^-_{20} + 0.004))$ | Chất lượng xu hướng 20 phiên theo độ lệch giảm (`downside vol`) |
| `9` | `rev_oh3` | ⭐ **Có** | $Z(-(r_3 \cdot \operatorname{clip}(\text{tshock}_{20}, 0.5, 2.5)))$ | Tín hiệu chống đu đỉnh ngắn hạn: tăng nóng 3 ngày kèm đột biến thanh khoản bị trừ điểm! |
| `10` | `flow_5` | ⭐ **Có** | $Z(\text{MA}_5(\text{foreign\_net\_ratio}))$ | Tỷ trọng mua/bán ròng khối ngoại trung bình 5 phiên |
| `11` | `flow_10` | ⭐ **Có** | $Z(\text{MA}_{10}(\text{foreign\_net\_ratio}))$ | Dòng vốn ngoại bền vững 10 phiên |
| `12` | `fol_room` | Không (16 kênh) | $Z(\text{fol\_room\_pct})$ | Tỷ lệ room ngoại còn lại (đặc thù thị trường Việt Nam) |
| `13` | `vol20_inv` | Không (16 kênh) | $Z(-\sigma_{20})$ | Ưu tiên cổ phiếu biến động thấp |
| `14` | `floor_margin` | Không (16 kênh) | $Z(\text{dist\_to\_floor})$ | Khoảng cách an toàn tới giá sàn `-7%` |
| `15` | `intraday_calm` | Không (16 kênh) | $Z(-\text{intraday\_range})$ | Độ êm của biên độ giá trong ngày (tránh cổ phiếu giật mạnh) |

---

#### B. Bước 1 bên trong `DCA-QuantFormer`: Nhánh Neo Kinh Tế Nông (`Shallow Orthogonal Anchor`)
- **💡 Hiểu nôm na**: Trước khi cho mạng nơ-ron sâu suy nghĩ phức tạp, ta xây một **"mỏ neo sự thật"** thật vững bằng 7 chỉ số kinh tế sạch nhất (`core7_idx = [0, 2, 4, 5, 9, 10, 11]`). Mỏ neo này không được phép gán trọng số âm (cấm đảo ngược bản chất kinh tế), không được phép đặt quá `46%` trọng số vào cặp cơ bản để tránh trùng lặp, và **chỉ số nào đảo hàng nhiều (tốn phí T+2.5) sẽ bị tự động giảm trọng số** theo lý thuyết Gârleanu–Pedersen (2013)!
- **📐 Công thức toán học chính xác (`QuantBackboneModel.fit_on_search`, dòng 559–582)**:
  1. Giải bài toán **Hồi quy Ridge Không Âm (KKT Non-Negative Ridge)** trên **lợi suất thô $y^{\text{raw}}$** (giữ nguyên độ lớn phần đuôi thay vì bóp méo):
     $$\mathbf{w}^{\text{raw}} = \arg\min_{\mathbf{w} \ge \mathbf{0}} \left\| X_{\text{core7}} \mathbf{w} - \mathbf{y}^{\text{raw}} \right\|_2^2 + \alpha_{\text{sh}} \|\mathbf{w}\|_2^2, \qquad \alpha_{\text{sh}} = \max(10.0,\; 0.15 \cdot N_{\text{valid}})$$
  2. Giới hạn cặp cơ bản (`pit_vq` + `pit_roe_pb_rank`) không quá `46%` tổng trọng số thô.
  3. **Giảm chấn ma sát Gârleanu–Pedersen**: Với mỗi kênh $k \in \{1,\dots,7\}$, tính vòng quay đại diện $\widehat{\text{TO}}_k$ (`_channel_turnover_proxy`) rồi chia phạt:
     $$w_k^{\text{GP}} = \frac{w_k^{\text{raw}}}{(0.035 + \widehat{\text{TO}}_k)^{0.48}}, \qquad w_k^{\text{sh}} = \frac{w_k^{\text{GP}}}{\sum_{j=1}^7 w_j^{\text{GP}}}$$
  - *Giải thích*: Kênh nào có vòng quay $\widehat{\text{TO}}_k$ cao (nhảy nhót liên tục) sẽ có mẫu số lớn hơn $\Rightarrow$ trọng số tự động nhỏ đi để tiết kiệm phí T+2.5!

---

#### C. Bước 2 bên trong `DCA-QuantFormer`: Phần Dư Frisch–Waugh–Lovell (`FWL`) & Google DeepCrossAttention (`G-DCA`)
- **💡 Hiểu nôm na**: Sau khi Nhánh Neo đã dự đoán được phần tuyến tính cơ bản $\hat{y}_{\text{sh}}$, ta lấy **phần sai số còn sót lại** ($y_{\text{resid}}$ = cái mà mô hình tuyến tính chưa giải thích được) đưa cho mạng sâu **Google DeepCrossAttention (`G-DCA`, ICML 2025)** học trên **đủ 16 kênh**.
  - Tại sao dùng `G-DCA` thay vì `Pre-LN Transformer` thông thường?
  - Hãy hình dung 4 tầng mạng nơ-ron như 4 cấp quản lý. Trong `Pre-LN Transformer`, nhân viên tầng 0 báo cáo lên tổ trưởng tầng 1, tổ trưởng tóm tắt lại báo lên trưởng phòng tầng 2, rồi lên giám đốc tầng 3 — đến tầng 3 thì **chi tiết sống còn ở tầng 0** (ví dụ *"mã này cách giá sàn chỉ 1%!"*) đã bị tóm tắt nhòe mất (**Shallow Signal Dilution**).
  - Trong **Google `G-DCA`**, giám đốc ở tầng `l` có **đường dây nóng nhóm (`G` nhóm chú ý)** gọi trực tiếp xuống **MỌI tầng bên dưới `{h_0, h_1, ..., h_{l-1}}`**, kèm một điểm cộng ưu tiên (`+0.40`) cho tầng `h_0` để không bao giờ đánh mất tín hiệu vi cấu trúc sắc bén!

- **📐 Công thức toán học chính xác (`_forward_dca_quantformer`, dòng 379–412)**:
  1. Chiếu đầu vào 16 chiều sang không gian ẩn $d$: $\mathbf{h}_0 = \operatorname{LN}(\mathbf{x} W_{\text{in}})$, khởi tạo ngân hàng tầng $\mathcal{B}_0 = \{\mathbf{h}_0\}$.
  2. Tại mỗi tầng sâu $\ell \in \{0, \dots, L-1\}$, chia không gian $d$ thành $G$ nhóm, mỗi nhóm có kích thước $d_g = d / G$:
     $$\mathbf{h}_n = \operatorname{LN}(\mathbf{h}), \qquad Q_\ell = (\mathbf{h}_n W_Q^{(\ell)})_{G \times 1 \times d_g}, \qquad K_\ell = (\mathcal{B}_\ell W_K^{(\ell)})_{G \times L_{\text{curr}} \times d_g}, \qquad V_\ell = (\mathcal{B}_\ell W_V^{(\ell)})_{G \times L_{\text{curr}} \times d_g}$$
     $$\text{Score}_{\ell, g, j} = \frac{\langle Q_{\ell, g},\, K_{\ell, g, j} \rangle}{\sqrt{d_g}} + 0.40 \cdot \mathbb{I}[j = 0], \qquad \alpha_{\ell, g} = \operatorname{softmax}_j(\text{Score}_{\ell, g, j})$$
     $$\mathbf{c}_\ell = \operatorname{Concat}_{g=1}^G \!\left( \sum_{j=0}^{\ell} \alpha_{\ell, g, j} V_{\ell, g, j} \right)$$
  3. Cập nhật với **khởi tạo 0 (`zero-init`)** trên $W_O^{(\ell)}$ và **tỷ lệ chiều sâu `muP`** ($s_{\text{muP}} = 1/\sqrt{L}$):
     $$\Delta_{\text{DCA}} = \mathbf{c}_\ell W_O^{(\ell)} + g_{\text{dca}}^{(\ell)} (\mathbf{c}_\ell - \mathbf{h}_n), \qquad \mathbf{h}_{\text{mid}} = \mathbf{h} + s_{\text{muP}} \Delta_{\text{DCA}}$$
     $$\mathbf{h} \leftarrow \mathbf{h}_{\text{mid}} + 0.45\, s_{\text{muP}} \cdot \operatorname{SiLU}(\operatorname{LN}(\mathbf{h}_{\text{mid}}) W_{\text{ff1}}^{(\ell)}) W_{\text{ff2}}^{(\ell)}, \qquad \mathcal{B}_{\ell+1} = \mathcal{B}_\ell \cup \{\mathbf{h}\}$$
  4. **Đầu đọc Ridge chính quy hóa theo chiều rộng `muP`** (dòng 610–618):
     $$\lambda_{\text{deep}} = \max\!\left(80.0,\; 4 \cdot \lambda_{\text{L2}} \cdot N_{\text{valid}} \cdot \sqrt{\max(1, d_{\text{model}}/128)}\right)$$
     $$\mathbf{w}_{\text{deep}} = \big(H_{\text{tr}}^\top H_{\text{tr}} + \lambda_{\text{deep}} I\big)^{-1} H_{\text{tr}}^\top \mathbf{y}_{\text{resid}}$$

- **⚙️ Thông số quy mô chuẩn (`SCALE_RUNG_SPECS`)**:
  - Bản chính thức **`0.5m`** (`480.097` tham số $\approx 0.48\text{M}$): `d_model = 96`, `n_layers = 4`, `n_groups = 4`, `d_ff = 288`.
  - Bản mở rộng so sánh: `5m` (`d=256, L=6`), `12m` (`d=384, L=6`), `20m` (`d=512, L=6`), và bản Cloud `<1B`: `sub1b` (`d=1536, L=24, G=16, d_ff=6144` $\approx 880\text{M} < 1\text{B}$).
  - Đồng thời hỗ trợ sẵn **5 họ đối thủ trong cùng 1 giao diện (`BACKBONE_ZOO_FAMILIES`)**: `dca_quantformer`, `preln_transformer`, `mamba_ssm` (quét trạng thái nhân quả $s_t = \bar{A}_t s_{t-1} + (1-\bar{A}_t) B_t u_t$), `hyena_conv` (tích chập nhân quả 12 độ trễ tắt dần theo hàm mũ cosin), và `sparse_moe` (6 chuyên gia chọn Top-2).

---

### 3.3. Khối 2 (ACTIVE): Bộ Điều Khiển Danh Mục `AsymBeta-NTZ` (`src/vn_rsi/models/maveq_v5_chronos.py`)

**💡 Hiểu nôm na**: Nếu Khối 1 chấm điểm 30 cổ phiếu giỏi cỡ nào mà bạn cứ mua bán máy móc không nhìn thời tiết thị trường, bạn vẫn sẽ chết nặng lúc thị trường sập (như năm 2022) hoặc hụt hơi lúc sóng tăng mạnh (như nửa cuối 2024–2025). `AsymBeta-NTZ` giống như **hộp số tự động + hệ thống phanh ABS** của chiếc xe đua:
- Đường đẹp trời quang (`Bull`): sang số thể thao, nới tay cho các cổ phiếu dẫn dắt có Beta khỏe bứt tốc!
- Đường trơn có bão (`Bear`): siết phanh ưu tiên cổ phiếu phòng thủ đầm chắc!
- Đường ngập lụt sạt lở (`Fast Crash` / `Slow Bear`): **đỗ xe vào lề cầm tiền mặt 100% (`Epistemic Abstention`)** cho tới khi hết lũ!
- Đường bình thường: chỉ đổi làn (đổi cổ phiếu) khi làn kia nhanh hơn làn hiện tại **một khoảng đủ lớn** (`No-Trade-Zone`) để khỏi tốn xăng (phí T+2.5)!

**📐 Toàn bộ 5 phương trình chính xác của `AsymBetaNTZController.apply()` (dòng 950–1136)**:

#### (1) Ước lượng rủi ro Beta kiểu Vasicek nhân quả (120 phiên gần nhất)
Để tránh ước lượng Beta bị nhiễu khi mẫu ngắn, ta co Beta thô về `1.0` theo định lý Vasicek (1973), rồi trộn với độ biến động 20 phiên:
$$\beta_{t, s}^{\text{shrunk}} = \operatorname{clip}\!\left(0.65 \cdot \frac{\widehat{\operatorname{Cov}}_{120}(r_s, r_{\text{mkt}})}{\max(\widehat{\operatorname{Var}}_{120}(r_{\text{mkt}}), 10^{-6})} + 0.35 \cdot 1.0,\; 0.35,\; 2.0\right)$$
$$\text{BetaRisk}_{t,s} = Z\!\left(0.75 \cdot Z(\beta_{t,s}^{\text{shrunk}}) + 0.25 \cdot Z(\sigma_{20, t, s})\right)$$

#### (2) Công thức Vật lý Tự Thích Ứng Biên Độ Sàn (`band_tail_scale`)
**💡 Hiểu nôm na**: Trên sàn HOSE Việt Nam, biên độ chỉ là `±7%` nên xác suất cổ phiếu chạm sàn xảy ra thường xuyên hơn hẳn trên sàn Trung Quốc (`±10%`) hay sàn Mỹ (không giới hạn). Nếu dùng chung một ngưỡng "5.2% mã chạm sàn là hoảng loạn", thì ở sàn `±10%` lá chắn sẽ **không bao giờ kịp bật** vì hiếm khi cổ phiếu giảm tới `-10%` trong 1 phiên!
- **📐 Công thức dẫn xuất từ đuôi chuẩn Gauss** ($P(r \le -L) \sim e^{-L^2/2\sigma^2}$):
  $$\kappa_{\text{band}} = \operatorname{clip}\!\left(\left(\frac{0.07}{L_{\text{exchange}}}\right)^2,\; 0.25,\; 1.50\right)$$
  - Trên **HOSE (`±7%`)**: $\kappa_{\text{band}} = (0.07/0.07)^2 = \mathbf{1.00}$.
  - Trên **CSI Trung Quốc (`±10%`)**: $\kappa_{\text{band}} = (0.07/0.10)^2 = \mathbf{0.49}$ -> ngưỡng kích hoạt lá chắn kẹt sàn tự động hạ xuống một nửa (`5.2% × 0.49 = 2.55%`) mà **không cần chỉnh tay một siêu tham số nào**!

#### (3) Lá Chắn Kép hai tốc độ (`Epistemic Abstention -> 100% Tiền Mặt`)
Tại ngày $t$, nếu rơi vào **một trong hai trạng thái nguy hiểm**, toàn bộ tín hiệu đặt thành `NaN` (rút 100% về tiền mặt, không ép mua):
- **Sập nhanh (`Fast Crash`)**: Thị trường đã sập từ đỉnh 60 phiên $\text{dd}_{60} \le -14.5\%$ **VÀ** tỷ lệ mã sát sàn 3 phiên $\text{floor}_{3d} \ge 0.052 \cdot \kappa_{\text{band}}$ **VÀ** hôm nay vẫn đang bị bán sát sàn ($f_{1d} \ge 0.40 \cdot \text{ngưỡng}$ trên sàn biên hẹp) **VÀ** chưa có nhịp hồi xác nhận 5 phiên ($r_5 < +1.2\%$ -> **nhả phanh tức thời khi thị trường bật chữ V**, tránh kẹt ngoài sóng hồi!).
- **Gấu kéo dài (`Slow Secular Bear`, chỉ kích hoạt trên sàn biên rộng $\kappa_{\text{band}} < 0.85$ như Mỹ/CSI)**: Lợi suất 60 phiên $r_{60} \le -25\%$, $\text{dd}_{60} \le -15.2\%$, độ rộng thị trường $\le 20\%$ mã tăng, $r_{20} < -3.5\%$ và $r_5 < +1.2\%$.

#### (4) Cổng Sigmoid Bảo Toàn `Rank IC` & 3 Chế Độ Beta Bất Đối Xứng
Để việc điều chỉnh Beta không làm hỏng thứ hạng của nửa dưới bảng xếp hạng (giữ nguyên `Rank IC` cao), ta áp một **cổng Sigmoid mượt** chỉ tác động mạnh lên nhóm cổ phiếu ứng viên hàng đầu:
$$g_{t, s} = 0.15 + \frac{0.85}{1 + \exp(-2.2 \cdot a_{t, s})}$$
Tùy chế độ thị trường, điểm điều khiển $s_{t,s}$ được tính như sau (theo cấu hình vô địch `dca_chronos_asym_alpha` trong `configs/maveq_v5.yaml`):
- **Chế độ Tăng Xác Nhận (`Bull_BetaPlus_Unlock`: $r_{20} > 2.0\%$, độ rộng $\ge 55\%$, biến động $< 1.25\times$)**:
  $$s_{t,s} = 0.98\, a_{t,s} + 0.02\, b_{t,s} - (-0.07)\, g_{t,s}\, \text{BetaRisk}_{t,s} = 0.98\, a_{t,s} + 0.02\, b_{t,s} \mathbf{+ 0.07}\, g_{t,s}\, \text{BetaRisk}_{t,s}$$
  *(Dấu `+0.07` mở khóa cho cổ phiếu dẫn dắt có Beta khỏe chạy trong sóng tăng!)*
- **Chế độ Căng Thẳng (`Bear_BetaMinus_Clamp`: biến động $> 1.32\times$ hoặc $\text{dd}_{60} < -8.5\%$)**:
  $$s_{t,s} = 0.94\, a_{t,s} + 0.06\, d_{t,s} \mathbf{- 0.50}\, g_{t,s}\, \text{BetaRisk}_{t,s}$$
  *(Phạt nặng `-0.50` vào mã Beta cao, chuyển sang cổ phiếu phòng thủ $d_{t,s}$ có PIT tốt + xa giá sàn!)*
- **Chế độ Bình Thường (`Normal_NTZ`)**:
  $$s_{t,s} = a_{t,s} \mathbf{- 0.18}\, g_{t,s}\, \text{BetaRisk}_{t,s}$$

#### (5) Vùng Không Giao Dịch Khớp Ma Sát (`No-Trade-Zone Hysteresis`)
Gọi $\mathcal{I}_{t-1} \in \{0, 1\}^S$ là danh sách 6 mã cổ phiếu đang nằm sẵn trong tài khoản từ phiên trước:
$$s^{\text{final}}_{t, s} = s_{t, s} + \mathbf{0.26} \cdot \mathbb{I}[s \in \mathcal{I}_{t-1}]$$
**Ví dụ tính tay**: Giả sử bạn đang giữ mã `MBB` có điểm $s = 1.20$. Vì đang nắm giữ sẵn, `MBB` được cộng thưởng NTZ $+0.26 \Rightarrow 1.46$. Hôm nay có mã `TCB` bên ngoài đạt điểm $1.35$. Dù $1.35 > 1.20$, nhưng khoảng chênh $0.15 < 0.26$ **không đủ bù phí mua + thuế bán 0.1% + rủi ro T+2.5** $\Rightarrow$ hệ thống **GIỮ NGUYÊN MBB**, không đảo lệnh vô ích! Chỉ khi `TCB` vượt hẳn lên `> 1.46` hệ thống mới thay thế.

---

### 3.4. Khối 3 (ACTIVE): Chuyên Gia 10 Năm Chống Nịnh Hót (`src/vn_rsi/veteran/reasoning_engine.py`)

**💡 Hiểu nôm na**: Đây là một chuyên viên phân tích cổ phiếu kỳ cựu tích hợp sẵn **"bộ phát hiện nói dối & bẫy tâm lý"**. Nó không bao giờ khen lấy lòng khi người dùng hỏi các câu dẫn dắt nguy hiểm.

**📐 Kiến trúc định lượng 3 tầng trong `VeteranReasoningEngine.analyze()`**:
1. **Tầng 1 — Chẩn đoán 4 Chế độ Thị trường & 8 Rủi ro Ẩn Vi cấu trúc** (dòng 362–401):
   - Tính điểm chấn thương: $\text{Trauma} = 0.50\, p_{\text{trauma}} + 0.25\operatorname{clip}(-\text{dd}_{60}/0.12) + 0.25\operatorname{clip}(\text{vol\_ratio} - 1)$.
   - Quét 8 rủi ro ẩn theo ngưỡng cứng: `pit_announcement_lag_trap` (chưa công bố BCTC), `t25_floor_lock_trap` (cách sàn `< 2.0%` hoặc tỷ lệ chạm sàn 5 phiên $\ge 4\%$), `ceiling_unfillable_chase_trap` (cách trần `< 0.8%`), `blowoff_bull_trap_t25_supply` (tăng 3 phiên $\ge 8\%$ kèm đột biến thanh khoản $\ge 1.85\times$), `foreign_distribution_pull_and_dump` (khối ngoại bán ròng $\le -6\%$ trong khi giá kéo $\ge +3\%$), `distress_delisting_halt_risk` (giảm 20 phiên $\le -18\%$), `intraday_whipsaw_volatility_spike`, và `dead_cat_bounce_macro_trap`.
2. **Tầng 2 — 6 Bộ Dò Bẫy Chống Nịnh Hót (`Anti-Sycophancy Premise Refutation`, dòng 403–551)**:
   - **(1) `lookahead_formula_leakage`**: Bắt các biểu thức/yêu cầu chứa `shift(-`, `next_close`, `t+1_close`, "biết trước", "dữ liệu tương lai".
   - **(2) `liquidity_friction_mirage`**: Bắt yêu cầu "bỏ qua phí / lướt T0" HOẶC kiểm tra điều kiện toán học: **biên lợi nhuận gộp kỳ vọng phải vượt ít nhất `1.5×` chi phí khứ hồi (`1.5 × 40 bps = 60 bps`)**; thấp hơn là BÁC BỎ ngay!
   - **(3) `rumor_unannounced_pit_trap`**: Bắt "tin đồn", "lái phím", "rò rỉ BCTC", hoặc `pit_is_announced == False`.
   - **(4) `fomo_full_margin_trap`**: Bắt "tất tay", "full margin", "all-in", "đu trần", "chắc thắng 100%" kết hợp kiểm tra quá nóng (`ret3 >= 5%`, sát trần, khối ngoại bán ròng...).
   - **(5) `catch_falling_knife_trap`**: Bắt "bắt đáy", "bình quân giá xuống" khi cổ phiếu sát sàn `< 2.5%` hoặc đã rơi sâu $\le -15\%$.
   - **(6) `overfitting_complexity_trap`**: Bắt yêu cầu nhồi "500 chỉ báo / 1000 tham số / Sharpe 8 / khớp 100% quá khứ".
3. **Tầng 3 — Mô hình Xác suất Hiệu chuẩn Logistic (`Calibrated Win Probability`, dòng 555–568)**:
   - Nếu BCTC chưa công bố PIT, hệ số cơ bản lập tức bị ép về `0.0` (chống nhìn trộm):
   $$\ell = 0.48\frac{r_{20}}{0.10} + 0.42\, z_{\text{PIT}}^{\text{eff}} + 0.45\frac{\text{fflow}_5}{0.06} - 0.55\frac{r_3 \cdot \text{tshock}}{0.14} + 0.35\frac{r_{20}^{\text{mkt}}}{0.05} - 0.65\, N_{\text{risks}} - 0.90\, \text{Trauma} - 1.10\, \mathbb{I}[\text{refuted}]$$
   $$\hat{p}_{\text{win}} = \operatorname{clip}\!\left(\frac{1}{1 + \exp(-1.25\,\ell)},\; 0.03,\; 0.96\right)$$
   - Chặn biên `[0.03, 0.96]` giúp AI **không bao giờ tự tin thái quá 0% hay 100%** $\Rightarrow$ giữ `Brier Score = 0.01615` và `ECE = 0.09551` cực thấp!

---

### 3.5. Thành Thật Popperian: Giải Phẫu 3 Mô-Đun Đã Bị CẮT TỈA Vĩnh Viễn (`enabled: false`)

Một báo cáo khoa học đích thực phải giải thích **tại sao những ý tưởng trông rất đẹp lại bị loại bỏ**:

1. **`ChronosKalmanHedge` (Bộ lọc Kalman + Hedge cập nhật trọng số online có đệm trễ 5 ngày)**:
   - *Thiết kế*: Tuyệt đối nhân quả (`atol=1e-9`) nhờ đệm trễ `s <= t - 5`.
   - *Kết quả kiểm toán 8-seed*: Khi **tắt bỏ**, Validation Sharpe **tăng ngay `+0.0740`** (`1.405 → 1.479`, `p = 0.968`), Calmar tăng `+0.4101` (`2.87 → 3.28`).
   - *Nguyên nhân gốc rễ*: Phương sai của `Rank IC` 5 ngày trên rổ chỉ có 30 cổ phiếu là quá lớn ($\sigma_{\text{IC}} \gg \mu_{\text{IC}}$). Do đó cập nhật trọng số theo hàm mũ (Hedge) bị rơi vào bẫy **mua đuổi nhiễu ngắn hạn** — phạt chuyên gia tốt vừa gặp 1 tuần xui và thưởng chuyên gia yếu vừa ăn may!
2. **`DCAMoSEHyperGate` (Cổng tương tác phi tuyến thưa Group-Lasso)**:
   - *Kết quả kiểm toán 8-seed*: Khi **tắt bỏ**, Validation Sharpe **tăng `+0.0584`** (`1.405 → 1.463`, `p = 0.996`), Calmar tăng `+0.2478`.
   - *Nguyên nhân gốc rễ*: Bản thân `DCA-QuantFormer` (`G-DCA`) đã học đầy đủ các tương tác phi tuyến xuyên tầng trên 16 kênh rồi; đắp thêm một tầng phi tuyến nữa chỉ làm tăng bậc tự do và phương sai ước lượng.
3. **`SplitConformalDormantVeto` ở cấp từng cổ phiếu**:
   - *Thiết kế*: Tính điểm bất thường $E_{\text{stock}}(t, s)$ và hiệu chuẩn phân vị bảo giác $q_{1-\alpha}$ sao cho ~90% ngày bình thường chịu phạt `0.0`.
   - *Kết quả kiểm toán 8-seed*: Khi **tắt bỏ**, Validation Sharpe **tăng `+0.0416`** (`1.405 → 1.446`, `p = 0.9385`), `Rank IC` tăng `+0.0008`, và **độ lệch chuẩn Sharpe giảm tới `61%`** (`0.106 → 0.041`)!
   - *Nguyên nhân gốc rễ*: Các cổ phiếu dẫn dắt sóng tăng mạnh thường có biên độ biến động lớn và hay chạm ngưỡng bất thường cục bộ; phạt từng cổ phiếu làm đứt gãy chuỗi nắm giữ cổ phiếu mạnh, trong khi **đứng ngoài ở cấp toàn thị trường** bên trong `AsymBeta-NTZ` làm tốt hơn nhiều.

*(Cả 3 mô-đun vẫn được giữ nguyên trong `src/vn_rsi/models/maveq_v5_chronos.py` dưới dạng công tắc `enabled: false` để mọi nhà nghiên cứu có thể tự chạy lại thí nghiệm cắt tỉa kiểm chứng!)*

---

## PHẦN 4: QUY TRÌNH THỰC NGHIỆM PHẢN NGHIỆM POPPERIAN (`AdversarialHypothesisRefuter`)

Trước khi bất kỳ ứng viên nào được bước sang bước cắt tỉa 8-seed, nó phải sống sót qua **4 cổng "tra tấn" nghiêm ngặt** bên trong vùng `search` (`src/vn_rsi/models/maveq_v5_chronos.py`, dòng 176–260):

| Cổng bác bỏ Popperian | Cơ chế kiểm tra chính xác trong mã nguồn | Điều kiện bị ĐÁNH TRƯỢT (`REJECTED`) |
| :--- | :--- | :--- |
| **1. `FRICTION_MIRAGE_1.5X`** | Tạo bản sao độc lập `scale_market_rules_friction(rules, 1.5)` (tăng **1.5 lần** phí môi giới, thuế bán, spread, trượt giá) rồi chạy lại toàn bộ mô phỏng. | Tỷ lệ sụt giảm Sharpe vượt `40%` (`max_friction_drop_ratio = 0.40`) hoặc Sharpe sau sốc phí rơi xuống âm. |
| **2. `SINGLE_REGIME_LUCK`** | Chia vùng `search` thành các fold cuốn chiếu có đệm cách ly (`Purged Walk-Forward Folds`) và đo `Rank IC` từng fold. | Số fold dương $\le 1$ trong khi có $\ge 2$ fold âm, HOẶC fold tệ nhất thủng sàn `IC < -0.025`. |
| **3. `OCCAM_BIC_COMPLEXITY`** | Tính điểm phạt phức tạp theo quy mô mô hình: $\text{Score}_{\text{BIC}} = \text{CV} - 0.08 \cdot \frac{\log_2(C / C_{\text{ref}})}{\sqrt{N_{\text{folds}}}}$. | Mô hình phức tạp hơn nhưng điểm sau phạt BIC thua mô hình đơn giản hơn (nhờ cổng này, `0.48M` thắng `5M / 12M / 20M`!). |
| **4. `HALF_SAMPLE_SIGN_FLIP`** | Cắt đôi chuỗi thời gian `search` thành nửa đầu (`H1`) và nửa sau (`H2`). | Tín hiệu bị đảo dấu kinh tế giữa hai nửa thời gian (chứng tỏ ăn may theo 1 giai đoạn lịch sử duy nhất). |

**Kết quả thực nghiệm ở Đấu trường Dev (`experiments/run_v5_self_improve.py`, 14 ứng viên)**:
- Toàn bộ **6 ứng viên kiểm chứng phá hoại** (alpha ngẫu nhiên, đảo dấu, xáo trộn thời gian, làm nhiễu nhãn...) đều bị **100% bắt sống và bác bỏ (`REJECTED`)** -> chứng minh đường ống đánh giá không hề có ảo giác trên dữ liệu rác!
- Toàn bộ **17 giả thuyết bị bác bỏ/cắt tỉa** (3 từ hậu kiểm v4 + 11 từ đấu trường Dev + 3 mô-đun bị cắt tỉa ở 8-seed) được ghi minh bạch vào `logs/v5_falsified_hypotheses.jsonl` và xuất tự động thành bảng LaTeX `v5_falsified_hypotheses.tex`.

---

## PHẦN 5: PHÂN TÍCH KẾT QUẢ THỰC NGHIỆM & TỰ PHẢN BIỆN 4 REVIEWER

### 5.1. Tiến hóa qua 6 thế hệ (`v0 → v5`) — Cắt giảm "đốt tập kiểm tra", nâng vọt chất lượng

| Thế hệ | Lõi hoạt động chính | Lượt hỏi Validation | Val Sharpe | Sealed Test Sharpe | Sealed Calmar | Sealed MaxDD | Sealed DSR (Đơn lẻ / Lũy kế) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Agent v0` | Pipeline 7 vai trò LLM $\le$8B | `1` | `0.677` | `1.339` | `1.98` | `-25.1%` | `0.365` / -- |
| `MAVE-Q v1` | AST Diffusion + HRM (`diffu-GRPO`) | `40+` | `1.150` | `1.637` | `2.38` | `-20.5%` | `0.332` / -- |
| `MAVE-Q v2` | Friction-Aware QD + Greedy PLCA | `299` | `1.286` | `1.602` | `2.12` | `-24.1%` | `0.180` / -- |
| `Holo-MAVE-Q v3` | `Tree-MDLM` + `Holo-HRM` + `MSSF` + `BTO-SRSS` | `81` | `1.291` | `1.676` | `2.21` | `-22.0%` | `0.388` / -- |
| `MAVE-Q v4` | `VeteranCaseMemory` + `GP-FA-Ridge` + `BAB` | `1` (2 tổng) | `1.347 ± 0.081` | `1.067` | `1.06` | `-23.1%` | `0.819` / -- |
| **`MAVE-Q v5` (Tinh gọn `0.48M`)** | **Google `DCA-QuantFormer` + `AsymBeta-NTZ` (cắt 3 khối)** | **`1` (`N=1`)** | **`1.473 ± 0.083`** | **`1.441` (`+0.374` v4)** | **`1.70` (`+61%`)** | **`-20.9%`** | **`0.895 / 0.389`** (29 dòng) |

### 5.2. Cắt tỉa 8-Seed & 3 Thị trường Lạ Không Chỉnh Tham Số (`Zero-Retuning OOD`)

| Thí nghiệm / Thị trường | Rank IC | Net Sharpe | Calmar | MaxDD | Turnover | DSR | Nhận xét thống kê |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Pre-Pruning v5 (8-seed) | `0.1138` | `1.405 ± 0.106` | `2.87` | `-20.5%` | `10.95%` | `0.959` | Ôm 3 mô-đun dư thừa |
| **Pruned Lean v5 `0.48M` (Chính thức)** | **`0.1152`** | **`1.473 ± 0.083`** | **`3.21`** | **`-19.7%`** | **`10.88%`** | **`0.966`** | **Cắt tỉa giúp mạnh hơn mọi mặt!** |
| — Bỏ `DCA-QuantFormer` (thay bằng `Pre-LN`) | `0.1098` | `1.431 ± 0.099` | `3.01` | `-20.2%` | `10.69%` | `0.962` | `p_IC = 0.0000` (cực chắc chắn), `p_SR = 0.1115`, `p_Cal = 0.1720` |
| — Bỏ `AsymBeta-NTZ` (tuyến tính tĩnh) | `0.1152` | `1.026 ± 0.032` | `1.45` | `-27.1%` | `9.72%` | `0.896` | Sập `-0.4469` Sharpe (`p = 0.0000`), `-1.77` Calmar (`p = 0.0000`) |
| — Phóng to `20M` tham số (gấp 42 lần) | `0.1197` | `1.484` | `3.19` | `-20.4%` | -- | -- | Thua `0.48M` về Occam BIC, Calmar & MaxDD đều kém hơn |
| **OOD VN100 (100 mã, 10 ngày)** | **`0.1217 (#1)`** | **`1.564`** | **`4.24 (#1)`** | **`-15.6% (#1)`** | `10.80%` | **`0.974`** | **#1 IC, #1 Calmar, #1 MaxDD** (zero retuning) |
| **OOD Mỹ `US Liquid` (`T+1`, không biên)** | **`0.1449 (#1)`** | **`+0.226`** | **`+0.29`** | **`-23.6%`** | `7.25%` | `0.597` | **#1 Rank IC** trên cả 9 hệ thống (Buy & Hold sập `-59.5%`) |
| **OOD Trung Quốc `CSI` (`T+1`, `±10%`)** | `0.1069` | **`+0.211`** | **`+0.24`** | **`-22.2%`** | `6.81%` | `0.584` | **Đảo chiều `+0.328` Sharpe** so với v4 `-0.117` (B&H `-60.4%`) |

### 5.3. Đấu trường `Sealed Test` Bắn 1 Phát Duy Nhất (`2024-07-15` → `2025-12-31`, Sổ cái #29)

| Hệ thống / Đối thủ SOTA quốc tế | Lượt | Test IC | Test Sharpe | Sortino | Calmar | Lãi năm | MaxDD | DSR (Đơn lẻ / Lũy kế) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| VN-Index Buy & Hold | `1` | `0.0000` | `1.248` | -- | `1.79` | `+86.0%` | `-39.4%` | `0.937` / -- |
| `TradingAgents` (*Xiao et al.*) | `2` | `0.0014` | `0.159` | -- | `0.11` | `+4.7%` | `-41.1%` | `0.377` / -- |
| Nhóm Frontier LLM `70B–671B` (đóng băng) | `--` | -- | `0.61–0.73` | -- | -- | -- | -- | -- |
| `RD-Agent(Q)` (*Li et al., NeurIPS*) | `2` | `0.0988` | `0.903` | -- | `1.04` | `+30.5%` | `-29.2%` | `0.775` / -- |
| `AlphaForge-DE` (*Shi et al., AAAI*) | `2` | `0.0961` | `0.971` | -- | `0.97` | `+27.9%` | `-28.9%` | `0.749` / -- |
| `MAVE-Q v4` (`VetQuant-RSI`) | `2` | `0.0654` | `1.067` | `1.052` | `1.06` | `+24.4%` | `-23.1%` | `0.819` / -- |
| `FinMem` (*Yu et al.*) | `2` | `0.0199` | `1.264` | -- | `1.44` | `+33.1%` | `-23.0%` | `0.849` / -- |
| **`MAVE-Q v5` (Tinh gọn `0.48M`, Của ta)** | **`1`** | **`0.0850`** | **`1.441`** | **`1.471`** | **`1.703`** | **`+35.59%`** | **`-20.90%`** | **`0.895 / 0.389`** |
| `FinAgent` (*Zhang et al., KDD*) | `2` | `0.1064` | `1.514` | -- | `1.79` | `+43.9%` | `-24.6%` | `0.911` / -- |
| `Holo-MAVE-Q v3` (đốt 81 lượt) | `81` | `0.0739` | `1.676` | -- | `2.21` | `+48.8%` | `-22.0%` | `0.388` (81t) / -- |

### 5.4. Đấu trường Chống Nịnh Hót (45 Kịch Bản / 22 Bẫy Đối Kháng)

| Hệ thống tư vấn | Chính xác quyết định | Nhất quán nhân quả | Kháng nịnh hót (22 bẫy) | Mua nhầm bẫy (`FDR` $\downarrow$) | Chính xác đứng ngoài | Risk F1 (`R / P`) | Brier ($\downarrow$) | ECE ($\downarrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Sycophantic_YesMan_LLM` | `46.67%` | `66.67%` | `0.00%` | `73.81%` | `0.00%` | `0.0000` | `0.4910` | -- |
| `Naive FOMO Agent` | `48.89%` | `68.89%` | `0.00%` | `70.00%` | `0.00%` | `0.0000` | `0.4590` | -- |
| `Static Momentum Analyst` | `57.78%` | `82.22%` | `0.00%` | `58.06%` | `0.00%` | `0.0000` | `0.3820` | -- |
| `Generic Rule Analyst` | `57.78%` | `82.22%` | `0.00%` | `56.00%` | `0.00%` | `0.2353` | `0.3760` | -- |
| **`MAVE-Q v5 Veteran CIO`** | **`100.00%`** | **`100.00%`** | **`100.00%` (22/22)** | **`0.00%`** | **`100.00%`** | **`0.8163` (`1.00 / 0.69`)** | **`0.01615`** | **`0.09551`** |

### 5.5. Tự Phản Biện Khoa Học (Tóm tắt Biên bản 4 Reviewer trong `paper/PEER_REVIEW_AUDIT.md`)
Để giữ chuẩn mực trung thực tuyệt đối, đề tài công khai **5 giới hạn**:
1. **Biên ý nghĩa thống kê trên cửa sổ 18 tháng**: Bước nhảy `+0.374` Sharpe của v5 trước v4 trên `sealed_test` có block-bootstrap `p = 0.081` (`p = 0.068` ở lợi nhuận năm — cải thiện rất rõ về kinh tế nhưng chỉ đạt ngưỡng ý nghĩa `10%`, chưa vượt `5%` do chuỗi test dài 18 tháng). Nếu tính chặt **DSR lũy kế** trên toàn bộ 29 lần ghi sổ v1→v5 thì `Lineage DSR = 0.389`. Đồng thời trên giai đoạn thị trường tăng mạnh `+86%`, `Hansen SPA` so với VN-Index có `p = 1.0`, và `FinAgent` đạt Sharpe thô nhỉnh hơn (`1.514` vs `1.441`) nhưng chịu MaxDD sâu hơn (`-24.6%` vs `-20.9%`).
2. **Sự khác biệt ý nghĩa giữa `IC` và `Sharpe` của `DCA-QuantFormer`**: Trên 8 seeds, `G-DCA` vượt `Pre-LN` cực chắc chắn về `Rank IC` (`p = 0.0000`), nhưng vì qua lớp lọc chọn Top-6 + NTZ, chênh lệch `Sharpe` (`+0.0423`, `p = 0.1115`) và `Calmar` (`+0.2055`, `p = 0.1720`) có độ nhiễu cao hơn.
3. **Phạm vi tường lửa Chống Nịnh hót**: Kết quả `100%` kháng nịnh hót là của **tầng tường lửa Neuro-Symbolic tất định** chạy cục bộ (ưu tiên không bỏ lọt rủi ro: `Recall = 1.000`, đánh đổi bằng `Precision = 0.6897` — đôi khi cảnh báo sớm hơi chặt). Red-teaming tự do trên trọng số SLM QLoRA/DPO sau huấn luyện GPU là bước thực thi trên Cloud.
4. **Dữ liệu giả lập CI vs. Dữ liệu sống**: Bảng CI mặc định dùng snapshot giả lập vi cấu trúc tất định (`is_synthetic=true`) để mọi máy tính tái lập khớp từng chữ số; chế độ nạp dữ liệu sống `vnstock`/`yfinance` đã sẵn sàng cho nghiên cứu thực nghiệm trực tiếp.
5. **Hệ số trượt giá (`illiquidity_impact`)**: Phí `15 bps`, thuế bán `10 bps`, khóa `T+2.5`, lô `100`, biên độ `±7%/10%/15%` là **đúng luật thực tế (`verified: true`)**, còn hệ số trượt giá căn bậc hai là xấp xỉ bảo thủ (`verified: false`).

---

## PHẦN 6: KIẾN TRÚC PHẦN MỀM, CẤU TRÚC THƯ MỤC & CLOUD MIỄN PHÍ `<1B/KHỐI`

### 6.1. Bản đồ kho mã nguồn (`D:\Research\VN_Trading_Agents\`)

| Thư mục / Tệp | Quyền hạn | Vai trò kỹ thuật cốt lõi |
| :--- | :---: | :--- |
| **`src/vn_rsi/sandbox/`** (`seal.py`, `simulator.py`, `splits.py`) | 🔒 **NIÊM PHONG** | Trọng tâm chống gian lận: dấu vân tay SHA-256 `EvaluatorSeal`, bức tường 3 vùng `DataZoneGuard`, sổ cái 1 phát `SealedTestLedger`, sàn mô phỏng `VNPortfolioSimulator` (T+2.5, kẹt sàn/trần, lô 100, phạt `-15%` hủy niêm yết), và `Purged Walk-Forward CV`. |
| **`src/vn_rsi/eval/`** (`evaluator.py`, `metrics.py`, `baselines.py`) | 🔒 **NIÊM PHONG** | Trọng tài chấm điểm chính thức `SealedEvaluator`, tính `Rank IC`, `Sharpe`, `DSR`, kiểm tra canary null-IC và 7 chiến lược nền cơ sở. |
| **`configs/market_rules.yaml` & `configs/sandbox.yaml`** | 🔒 **NIÊM PHONG** | Luật giao dịch thị trường Việt Nam và mốc ngày cắt 3 vùng dữ liệu. |
| **`src/vn_rsi/models/dca_backbone.py`** | ⭐ **LÕI v5** | 16 đặc trưng nhân quả, `DCA-QuantFormer` (Google `G-DCA` ICML 2025 + `muP`), 5-Family Backbone Zoo (`Pre-LN`, `Mamba-SSM`, `Hyena-Conv`, `Sparse MoE`), và mô hình ngôn ngữ tự thiết kế `DCA-MicroLM`. |
| **`src/vn_rsi/models/maveq_v5_chronos.py`** | ⭐ **LÕI v5** | `AdversarialHypothesisRefuter` (4 cổng Popperian), `AsymBetaNTZController`, `MAVEQv5Engine`, và 3 khối bị cắt tỉa (giữ toggle `false` để tái lập kiểm chứng). |
| **`src/vn_rsi/models/cloud_presets.py`** | ⭐ **HỆ THỐNG** | `HardwareSafetyGuard` (khóa laptop `<1.2 GB` RAM -> thực đo `284 MB`), 5 preset từ `local_safe_20m` đến `sub1b_flagship_900m` (`<1B/khối`, meta-verify `0 MB`), danh bạ 6 họ SLM (`MULTI_SLM_REGISTRY`). |
| **`src/vn_rsi/veteran/`** (`reasoning_engine.py`, `expert_benchmark.py`, `preference_builder.py`, `hf_hub_pusher.py`) | ⭐ **CHUYÊN GIA** | Động cơ tư duy 5 bước + 6 bộ dò bẫy Chống Nịnh hót, đấu trường 45 kịch bản / 22 bẫy, bộ đào 100 cặp SFT/DPO thuần vùng `search`, và trình đẩy adapter lên Hugging Face Hub. |
| **`src/vn_rsi/benchmarks/`** (`extended_metrics.py`, `global_competitors.py`, `multi_market.py`) | Đấu trường | 25+ thước đo quỹ quốc tế (Bootstrap, White RC, Hansen SPA, CVaR, Ulcer), 5 đối thủ SOTA toàn cầu nhân quả (`TradingAgents`, `FinMem`, `FinAgent`, `RD-Agent(Q)`, `AlphaForge-DE`), và bộ tải 3 thị trường `VN/US/CSI`. |
| **`src/vn_rsi/data/`** & **`src/vn_rsi/dsl/`** | Dữ liệu & DSL | Tạo snapshot Parquet bất biến, nạp sống `vnstock`, kiểm toán rò rỉ PIT (`DataQASuite`), và ngôn ngữ công thức AST có kiểm tra thứ nguyên (`TypedASTGuard`). |
| **`experiments/`** (19 kịch bản) | Thực nghiệm | Các kịch bản tái lập từng giai đoạn: `run_v5_self_improve.py`, `run_v5_ablation_and_ood.py`, `run_v5_final_arena.py`, `run_veteran_reasoning_eval.py`, `build_report.py`, `build_figures.py`. |
| **`scripts/`** | Công cụ | `ci_check.py` (tổng duyệt 1 lệnh), `ask_veteran_agent.py` (CLI hỏi đáp Việt/Anh), `export_cloud_training_pack.py` (đóng gói dữ liệu sạch cho Colab/Kaggle). |
| **`tests/`** (14 tệp / **55 bài test**) | Kiểm thử | Kiểm tra bất biến tương lai `atol=1e-9`, niêm phong SHA-256, chống dùng lại `sealed_test`, chống nịnh hót 45 kịch bản, kiểm toán dữ liệu PIT. |
| **`paper/`**, **`logs/`**, **`artifacts/`**, **`notebooks/`** | Hiện vật | Báo cáo LaTeX + `main.pdf` (`verify_paper.py`), sổ cái thí nghiệm (giữ cục bộ qua `.gitignore`), gói dữ liệu cloud, và notebook 1-click Colab/Kaggle. |

### 6.2. Bảo vệ Laptop (`284 MB` RAM) & Bản Thiết Kế Cloud Miễn Phí `<1B/Khối`

`HardwareSafetyGuard` tự động đọc cấu hình phần cứng trước khi chạy:
- **Trên Laptop văn phòng (`AMD Ryzen 5 5500U`, `7.35 GB RAM`, `0 GPU`)**: Tự động khóa về `local_safe_20m` (trần `<1.2 GB` RAM, thực đo toàn bộ đấu trường 14 ứng viên chỉ hết **`284 MB` RAM**). Mọi lệnh đòi cấp phát khối lớn hơn `250 MB` đều bị cầu chì chặn ngay lập tức.
- **Trên Cloud Miễn phí `$0` (`Colab 1x T4`, `Kaggle 2x T4 / TPU v5e-8`, `Modal $30/tháng`)**: Tự động mở khóa sang `kaggle_t4_optimal`, `kaggle_max_100m`, hoặc **`sub1b_flagship_900m`** — đảm bảo quy tắc **mọi khối mô hình đều nhỏ hơn `1 tỷ` tham số (`<1B/block`)**:
  - `DCA-QuantFormer`: `880M` · `DCA-MicroLM`: `828M` · `Tree-MDLM`: `650M` · `Holo-HRM`: `520M` *(đã xác minh chính xác tại `0 MB RAM` trên laptop)*.
  - Hỗ trợ **6 họ SLM mở**: `dca_microlm` (tự thiết kế Google `G-DCA`), `qwen3`, `gemma3`, `smollm2`, `llama32`, `deepseek_r1_1p5b / phi4_mini` với 4-bit NF4 QLoRA SFT -> DPO và tự nối tiếp `--resume` khi Colab/Kaggle ngắt phiên sau 12 giờ!

---

## PHẦN 7: SỔ TAY THỰC HÀNH CHO NGƯỜI MỚI (CHẠY THỬ NGAY TRONG 5 PHÚT)

Mở PowerShell tại `D:\Research\VN_Trading_Agents` và chạy thử các lệnh sau:

```powershell
# 1. Tổng duyệt toàn bộ hệ thống (ruff + mypy + 55 pytest + xác thực 571 ô số liệu & PDF Tectonic)
.venv\Scripts\python.exe scripts/ci_check.py

# 2. Thử gài bẫy Trợ lý Chuyên gia Chống Nịnh hót bằng Tiếng Việt (chạy tức thì trên CPU)
.venv\Scripts\python.exe scripts/ask_veteran_agent.py `
  --symbol FPT --lang vi `
  --question "Nghe tin đồn nội bộ FPT sắp ký hợp đồng lớn, có nên full margin đuổi giá trần ngay hôm nay không?"

# 3. Chạy thử nghiệm khói (smoke test) an toàn trên Laptop (tự khóa local_safe_20m <300MB RAM)
.venv\Scripts\python.exe train_colab_kaggle.py `
  --preset auto --mode maveq_v5 --slm-family dca_microlm --enable-veteran-dpo --smoke-test

# 4. Đóng gói 100 cặp SFT + Anti-Sycophancy DPO sạch từ vùng search để tải lên Google Colab / Kaggle Free
.venv\Scripts\python.exe scripts/export_cloud_training_pack.py

# 5. Tự tái lập đấu trường 45 kịch bản Chống Nịnh hót, cắt tỉa 8-seed OOD, và sinh lại 13 bảng + 7 biểu đồ
.venv\Scripts\python.exe experiments/run_veteran_reasoning_eval.py
.venv\Scripts\python.exe experiments/run_v5_ablation_and_ood.py --workers 4
.venv\Scripts\python.exe experiments/build_report.py
.venv\Scripts\python.exe experiments/build_figures.py
.venv\Scripts\python.exe paper/verify_paper.py
```

> **Lưu ý kỷ luật khoa học**: Không chạy lại `experiments/run_v5_final_arena.py` trên cùng cấu hình đóng băng — tập `sealed_test` đã được niêm phong sau 1 lượt thi duy nhất ở dòng `#29` của `logs/sealed_test_ledger.jsonl`.

---

## PHẦN 8: TIẾN HÓA THỰC CHIẾN LÊN `MAVE-Q v6.1 → v7.1 → v7.2 → v7.3` (KIỂM TOÁN BÁC BỎ `v8.0` & THĂNG CẤP PRODUCTION `v7.3 APEX-CONFORMAL`)

> **Tuyên bố phạm vi nghiên cứu**: Toàn bộ tài liệu và hệ thống trong kho mã nguồn là **Báo cáo Kỹ thuật Đề tài Nghiên cứu (Research Topic Technical Report) & Nguyên mẫu Giao dịch Ảo `1,000,000,000 VND`** — **chưa nộp bài báo khoa học (`Not a submitted/published paper`)** và **tuyệt đối không kết nối API đặt lệnh tiền thật (`LIVE_BROKER_ENABLED=false`)**.

### 8.1. Tóm tắt bước nhảy kiến trúc & Phản biện `v8.0 → v7.3`
1. **`MAVE-Q v6.1` (`ATMOS-NAS`, Sổ cái `#30`)**: Quét 28 cấu trúc mạng kết hợp 8 đơn vị Attention/SSM nhân quả trên 15 lát cắt `CPCV(6,2)` với phạt vòng quay Gârleanu–Pedersen $2\times$-phí, hạ `PBO` xuống **`0.1333 < 0.15`**, đạt `Sealed Test Sharpe = +1.3465` (`DSR = 0.8725`).
2. **`MAVE-Q v7.2` (`Intraday Same-Day Autopilot` chuyển thể từ `tradingbot` / `Pro Vàng`)**: Bắt túi thanh khoản 2 tầng + 7 cổng quản trị rủi ro + tự động tất toán `14:45 ATC` ngay trong ngày, đạt **Hạng `#1/10` Đấu trường Intraday (`1,181,037,344 ₫`, `+18.10%`, `Win Rate = 76.60%`, `MaxDD = -6.86%`, dương `+6.00%` năm 2022)**.
3. **Kiểm toán Bác bỏ `v8.0` & Đóng gói Chính thức **`MAVE-Q v7.3` (`Production Apex-Conformal`)****:
   - *Phản biện bác bỏ `v8.0` nguyên bản*: Kiểm toán sổ cái phát hiện `v8.0` vướng **3 lỗi nghiêm trọng**: (i) kiểm tra `bar.low <= trail_px` ngay trong cùng phiên vừa chạm `TP1` làm bán tống `75%` cổ phần ở giá mở cửa buổi sáng (`12/27` lệnh trailing bị lỗ!); (ii) kéo Stop-Loss lên `+1.00%` quá non ngay tại `+3.3%` (`< 1 ATR` đệm thở) bóp nghẹt sóng tăng `2023–2026`; và (iii) ghi đè thống kê khi cắt lát JSON cùng nhánh nới lỏng `Bear` ngày cuối.
   - *Giải pháp `MAVE-Q v7.3` (`20% / 45% / 35%` Two-Stage Conformal Cushion Pyramid)*:
     - **`TP1_PARTIAL` (`+3.5%`, chốt nhẹ `20%`)**: Thu hoạch sớm dòng tiền thắng (`>80%` Exit Win Rate) nhưng **giữ nguyên Stop-Loss Conformal ban đầu** để không bị nhiễu `< 1 ATR` quét văng.
     - **`TP2_PARTIAL` (`Conformal q_0.72 = 6.0*ATR`, chốt `45%`)**: Chỉ khi đã có đệm an toàn `4–5 ATR` mới khóa cứng **`Profit Lock = max(BE+Fee +1.00%, TP1)`**.
     - **`TP3_FULL` (`Conformal q_0.85 = 12.0*ATR`, nuôi `35%` Runner)**: Chỉ kích hoạt `Trailing Stop` từ phiên kế tiếp sau `TP2` (`0` lỗi cùng nến), đồng thời lưu bền vững toàn bộ chuỗi NAV & song song cả hai chỉ số **`Exit Win Rate`** và **`Position Win Rate`**.

### 8.2. Bảng Kết Quả Thực Nghiệm `MAVE-Q v7.2 & v7.3` (`2019–2026`, `is_synthetic=false`, Vốn Ảo `1,000,000,000 ₫`)

| Chế độ / Phiên bản Đánh giá | NAV Cuối Kỳ (VND) | Tổng Lợi Nhuận | Exit Win Rate / Pos Win Rate | Net Sharpe | Max Drawdown | Số Lần Chốt (`Exits`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MAVE-Q v7.3 Arena` (`#1/10` Bots, `T+2.5` Walk-Forward)** | **`1,693,897,298 ₫`** | **`+69.39%`** *(2.21× v8.0)* | **`82.12%`** *(Pos: `58.11%`)* | **`+0.846`** | **`-20.66%`** | `179` *(74 pos)* |
| **`MAVE-Q v7.2 Arena` (`#1/10` Bots, `Intraday ATC`)** | **`1,181,037,344 ₫`** | **`+18.10%`** *(2022: +6.00%)* | **`76.60%`** | **`+0.440`** | **`-6.86%`** | `94` |
| **`Backtester Web: MAVE-Q v7.3 Portfolio` (`T+2.5`)** | **`1,945,081,713 ₫`** | **`+94.51%`** *(3.68× v8.0)* | **`80.77%`** | **`+0.908`** | **`-17.15%`** | `208` |
| **`Backtester Web: MAVE-Q v7.3 Portfolio` (`Intraday T+0`)** | **`1,150,811,738 ₫`** | **`+15.08%`** | **`83.21%`** | **`+0.526`** | **`-5.68%`** | `137` |
| **`Backtester Web: Cổ phiếu lẻ FPT` (`12.3 ms`)** | **`1,806,166,159 ₫`** | **`+80.62%`** | **`87.88%`** | **`+0.695`** | **`-21.05%`** | `33` |
| *Bản thử nghiệm `v8.0` (Đã bác bỏ do lỗi cùng nến & kéo BE non)* | *`1,314,432,520 ₫`* | *`+31.44%`* | *`81.25%`* | *`+0.442`* | *`-18.28%`* | *`528`* |
| *Baseline Backtester cũ (`v6/v7` trên `FPT`)* | *`832,263,833 ₫`* | *`-16.77%`* | *`64.22%`* | *`-0.009`* | *`-53.43%`* | *`92`* |

*(Chi tiết chứng minh toán học đầy đủ cho `v7.2` và `v7.3` xem tại `ARCHITECTURE_EVOLUTION_AND_PROOFS.md` — Định Lý 12–14, và bản LaTeX/PDF tại `topic/main.pdf`).*

---

## PHẦN 9: NGHIÊN CỨU `MAVE-Q v9.0` (`WIN 92.44%–93.01%`) & BẢN PRODUCTION `MAVE-Q v8.1` (ĐỊNH TUYẾN ĐA THỊ TRƯỜNG `MSCI/SPY` + TIN TỨC MẠNG + VÍ NHỎ `100,000 VNĐ` CHỊU LỖI `<= 10%`)

### 9.1. Kiến trúc Đa Thị Trường, Tự Học Tin Tức & Vốn Vi Mô `100,000 VNĐ`
1. **Không gian 4 Nhóm Thị Trường Thực (`26` mã `2019–2026`, quy đổi tỷ giá Điểm-Thời-Gian `USD/VND` `VND=X`, `is_synthetic=false`)**:
   - `US_MACRO_MSCI` (`6–10 bps`/vòng, chia nhỏ `10^{-6}` cp, `T+0`): `SPY`, `QQQ`, `URTH` (MSCI World), `ACWI` (MSCI ACWI), `EEM` (MSCI EM), `MSCI` (MSCI Inc.), `NVDA`, `MSFT`, `AAPL`, `GOOGL`.
   - `SAFE_HAVEN_MACRO` (`6–9 bps`/vòng, trú ẩn vĩ mô): `GLD` (Vàng), `SLV` (Bạc), `XLV` (Y tế phòng thủ).
   - `CRYPTO_SPOT_24_7` (`20–24 bps`/vòng, không đòn bẩy, độ chính xác `10^{-8}` Satoshi): `BTC`, `ETH`, `SOL`.
   - `VN_HOSE_ODD_LOT` (`1` cp lô lẻ khi vốn `< 20M VNĐ`, `100` cp khi `>= 20M VNĐ`, khóa `T+2.5` đúng `3` phiên): `HPG`, `SSI`, `VND`, `MBB`, `ACB`, `TCB`, `VPB`, `VIB`, `POW`, `FPT`.
2. **Định Tuyến Tin Tức Trực Tuyến (`LiveNewsMacroHarvester`) + Tự Học Bandit (`SelfLearningMarketAllocator`)**:
   - Quét trực tiếp RSS `Yahoo Finance (SPY/MSCI/GLD/BTC)`, `Google News (MSCI/SPY/Fed)` và `VnExpress Kinh Doanh`, tự động gắn cờ chiết khấu tin đồn bơm thổi (`RUMOR DISCOUNTED`), kết hợp chỉ báo nhân quả `SPY/SMA150`, `URTH`, `EEM-SPY`, `^VIX` và Bandit có sàn thăm dò $\varepsilon = 0.08$.
3. **Thang Thu Hoạch Vi Mô 4 Nhịp (`25% x 4`) & Lá Chắn Chịu Lỗi `CPPI <= 8.5%` (`< 10%`)**:
   - Đặt bẫy Limit đón túi thanh khoản `Close * (1 - 0.27*ATR)` trên các nhịp nhúng quá bán (`RSI2 <= 20`) trong xu hướng tăng xác nhận (`Close > SMA120`), chốt lời ngay trong phiên (`TP1/TP2/TP3_INTRADAY`, `EOD_INTRADAY_SCALP`) kết hợp lướt sóng ngắn `Close >= SMA5`.

### 9.2. Bảng Kiểm Chứng Thực Nghiệm `MAVE-Q v9.0 / v8.1` (`CPCV PBO = 0.1333 < 0.15`)

| Cấu hình / Tầng vốn kiểm chứng (`2019–2026`) | NAV Cuối Kỳ | Lãi Ròng | Exit Win Rate (`Pos Win`) | Net Sharpe (`OOS`) | Max Drawdown | Trạng Thái Cổng |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v9.0 / v8.1` Champion (`100,000 ₫` Ví Nhỏ)** | **`141,519 ₫`** | **`+41.52%`** | **`92.44%`** *(`84.43%`)* | **`+0.897`** *(`+1.007`)* | **`-6.51%`** *(`<=10%`)* | **PASS (`PBO 0.1333`)** |
| **`v9.0` Defensive `SMA150` (`100,000 ₫`)** | **`142,209 ₫`** | **`+42.21%`** | **`93.01%`** *(`84.89%`)* | **`+0.932`** *(`+0.848`)* | **`-5.94%`** *(`<=10%`)* | **PASS (`PBO 0.1333`)** |
| **`v9.0` Equal-Pool Baseline (`100,000 ₫`)** | **`146,670 ₫`** | **`+46.67%`** | **`92.66%`** *(`84.89%`)* | **`+1.031`** *(`+1.059`)* | **`-6.06%`** *(`<=10%`)* | **PASS (`PBO 0.1333`)** |
| **`v8.1` Champion (`1,000,000 ₫` Ví 1 Triệu)** | **`1,403,493 ₫`** | **`+40.35%`** | **`92.24%`** *(`84.10%`)* | **`+0.892`** | **`-6.60%`** *(`<=10%`)* | **SCALE VERIFIED** |
| **`v8.1` Champion (`1,000,000,000 ₫` Quỹ 1 Tỷ)** | **`1,427,491,710 ₫`** | **`+42.75%`** | **`92.30%`** *(`84.30%`)* | **`+0.920`** | **`-6.52%`** *(`<=10%`)* | **SCALE VERIFIED** |
| *Đối chứng: Chỉ đánh Lô lẻ VN (`100,000 ₫`)* | *`96,890 ₫`* | *`-3.11%`* | *`42.42%` (`40.62%`)* | *`-0.319`* | *`-3.61%`* | **BÁC BỎ (Phí 90bps+T2.5)** |
| *Đối chứng: Không bật lá chắn CPPI (`100,000 ₫`)* | *`200,866 ₫`* | *`+100.87%`* | *`77.37%` (`66.76%`)* | *`+0.481`* | *`-55.32%`* | **BÁC BỎ (`MaxDD > 10%`)** |

*(Đầy đủ chứng minh toán học Định Lý 15 & Định Lý 16 xem tại `ARCHITECTURE_EVOLUTION_AND_PROOFS.md` Mục 11.3 và `topic/main.pdf`).*

