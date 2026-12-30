# gft-lab

Kiểm toán exact-Fraction abstract arXiv:2612.44613 — *Gradient-Guided
Fine-Tuning* (Dushyant Singh Chauhan, Nils Lukas, nộp 28/12/2026).
Chỉ đọc abstract chính thức trên arXiv, không tái lập huấn luyện gốc.

GFT thay việc bắt chước token của SFT bằng căn chỉnh activation theo hướng
nhạy với đáp án (gradient của NLL đáp án tham chiếu), gộp mọi decoder layer
bằng trọng số chuẩn hóa, cộng KL regularization trên ngữ cảnh do student tự
sinh để chống sụp đổ sinh văn bản cuối huấn luyện. Đánh giá trên 3 benchmark
toán (GSM8K, MATH Intermediate Algebra, MATH Precalculus) × 3 cỡ Qwen3
(0,6B/1,7B/4B). Cấu hình GFT tốt nhất hơn SFT 0,8–3,6 điểm trên GSM8K và
7–33 điểm trên hai môn MATH. Abstract không nêu accuracy tuyệt đối, gain
từng ô, số cấu hình đã thử, seed/CI, hay chi phí tính toán.

## Phát hiện

- **Hai khoảng gain không giao nhau**: gain MATH nhỏ nhất (7) vẫn gấp
  35/18 ≈ 1,94 lần gain GSM8K lớn nhất (3,6), cách nhau 17/5 = 3,4 điểm.
  Abstract không phân biệt được hai cách đọc: GFT mạnh hơn hẳn trên MATH,
  hay SFT trên GSM8K đã gần trần nên còn ít khoảng trống.
- **Tỉ lệ max/min gần như nhau ở hai nhóm**: GSM8K 9/2 = 4,5 lần, MATH
  33/7 ≈ 4,71 lần — độ trải tương đối theo cỡ model/môn tương tự nhau dù
  độ lớn tuyệt đối chênh ~9 lần ở trung điểm (11/5 vs 20 điểm).
- **+33 điểm hàm ý nền SFT ≤ 67%** ở ô đạt max; cắt lỗi tương ứng 41,25%
  (nền 20%) tới 82,5% (nền 60%). Ngược lại +0,8 điểm ở nền 95% là cắt 16%
  lỗi — gain điểm nhỏ chưa chắc yếu, gain điểm lớn chưa chắc mạnh, nếu
  không có accuracy tuyệt đối.
- **"Best configuration" không mẫu số**: cả 9 ô đều dương theo khoảng đã
  in (sign-test đồ chơi p = 1/512), nhưng số cấu hình đã thử không nêu;
  đồ chơi best-of-k: k = 20 cho xác suất 3,83% có một cấu hình toàn dương
  do may rủi, k = 100 cho 17,76%. Hiệu ứng chọn lọc không định lượng được
  từ abstract.
- **Chi phí không nêu**: GFT phải sinh đáp án student, replay cả reasoning
  tham chiếu lẫn student (2 forward so với 1 của SFT), tính gradient NLL
  đáp án và KL trên ngữ cảnh student — sàn lượt forward đã gấp đôi, chưa
  kể sinh văn bản tự hồi quy. Gain chưa quy ra được theo ngân sách tính.
- **Độ chính xác in trộn**: GSM8K một thập phân (độ rộng thật của khoảng
  trong [2,7; 2,9)), MATH số nguyên (độ rộng thật trong [25; 27)).
- Khoảng gain theo cỡ model không nói gain tăng hay giảm theo cỡ: model
  nhỏ nhất (0,6B) có thể là ô +33 vì nhiều khoảng trống nhất — abstract
  im lặng, nên xu hướng theo scale (0,6→4B là 20/3 ≈ 6,67 lần tham số)
  không suy được.

## Chạy

```bash
python3 benchmark.py          # in các bảng kiểm toán
python3 -m unittest -v        # 10 test, thư viện chuẩn thuần
```

## English summary

Exact-Fraction audit of the arXiv:2612.44613 abstract (Gradient-Guided
Fine-Tuning vs SFT, 3 math benchmarks × 3 Qwen3 sizes, best-config gains
+0.8–3.6 pts GSM8K, +7–33 pts MATH). The two gain ranges are disjoint
(min MATH ≈ 1.94× max GSM8K), +33 pts implies an SFT baseline ≤ 67%, the
"best configuration" selection effect is unquantifiable without the number
of configs tried, and GFT's extra compute (student generation + dual replay)
is unpriced in the abstract. Stdlib-only Python, 10 tests.
