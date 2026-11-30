# Báo cáo Day 16 · Neural Network Foundation
**Nguyễn Mạnh Tường · 2A202603646 · mã phiên D16-KFQ7RNPNJJ · seed 953256041**
Ngày thực hiện: 30/11/2026 (ICT). Có trợ lý hỗ trợ thực thi, dự đoán và phân tích; chưa thực hiện bảo vệ miệng của học viên.

## 0. Kết quả và trạng thái
**Val 92.95% (3597/3870), macro-F1 90.45%, 950,315 tham số.** 31 lượt chính, 100% có dự đoán trước, MAE **2.062 điểm phần trăm**. Mọi lượt đối chứng chỉ đổi một khóa; `final` chạy lại nguyên cấu hình tham chiếu. Đã nhận `test_images.npz` chính thức từ coach; sinh `submission/predictions.csv` bằng model đã chốt. Test không có nhãn nên **chưa biết accuracy test hay điểm cộng**. Không suy điểm test từ val.

Tái lập bitwise chỉ được kiểm trong cùng môi trường (Python 3.10, PyTorch 2.14.1+cpu, CPU 2 luồng). Chưa kiểm ở phiên bản PyTorch khác, kết quả có thể lệch nhẹ. Đây là kiểm tra tại máy, chưa phải `grade.py --reproduce` của coach.

## 1. Vì sao A học kém?
A đạt train 52,83% / val 45,45%; cả hai loss còn giảm, tỷ lệ gradient đầu/cuối là 0,853: biểu hiện underfit. Loss bước 0 **3,7624 ≈ ln(43) = 3,7612** chỉ xác nhận thang logits/loss ban đầu hợp lý, không chứng minh nhãn đúng hay toàn pipeline đúng. Với batch 16 ảnh, A còn loss **1,8490** sau 200 bước; bật chuẩn hóa giúp loss xuống **0,0182**. Khả năng ghi nhớ batch nhỏ loại trừ giả thuyết vòng backprop/cập nhật hoàn toàn không hoạt động; A học chậm ở thang đo ban đầu. HOG mean 0,019–0,318/std 0,047–0,205; màu mean 0,267–0,390/std 0,186–0,275. B chỉ đổi chuẩn hóa, val lên **88,79%**: bằng chứng thang đo ảnh hưởng lớn. Mean/std chỉ từ train; các phép kiểm nhỏ không đo tổng quát hóa và không loại trừ mọi lỗi dữ liệu.

## 2. Thí nghiệm và ba hình trình chiếu
B→C thêm momentum: 88,79→91,45%. E Adam cùng lr 0,01 chỉ 85,06%; E-lr với lr 0,001 lên 91,24%: optimizer cần lr phù hợp. H→I dropout: 91,73→92,38%; J decay không giúp thêm. K cosine trên I giảm xuống 92,12%; L-noise 92,48%, L-smooth 92,74%. Bất ngờ lớn nhất: X-AdamW được dự đoán 91% nhưng chỉ 52,97%, train 62,6% và gradient tối đa 143,78 vẫn hữu hạn. Đọc chi tiết đường loss/accuracy cho thấy tối ưu không ổn định; dropout không bảo đảm ổn định với lr quá lớn. Giữ nguyên dự đoán sai và kiểm tra giảm riêng lr ở X-lr. M-Sigmoid sâu 4,65%, gradient đầu/cuối 6,04e-5; cùng kiến trúc ReLU 82,14%, Tanh 87,24%; sigmoid một lớp 91,81%: vấn đề là tương tác độ sâu–activation. Sigmoid sâu luôn đoán lớp 38, không phải lớp đông nhất.

### 2b. Ba hình trình chiếu

**Hình 1 — A, underfit:** train 52,83% / val 45,45%, loss còn giảm → chưa học đủ trong ngân sách → bật chuẩn hóa ở B để kiểm tra thang đo đầu vào.

![A: train và validation accuracy thấp, hai loss còn giảm](docs/report-figures/A-curves.png)

**Hình 2 — E, overfit / lr chưa phù hợp:** train 98,90% / val 85,06%, val loss tăng mạnh → khoảng cách tổng quát hóa và dấu hiệu quá tự tin trên lỗi → giảm riêng lr từ 0,01 xuống 0,001 ở E-lr, val lên 91,24%.

![E: train accuracy cao hơn validation, validation loss tăng mạnh](docs/report-figures/E-curves.png)

**Hình 3 — D-large, gradient nổ:** gradient đạt khoảng 4,68e18 rồi loss không hữu hạn → lr 0,5 quá lớn với momentum 0,9 → giảm lr trước khi thử tiếp.

![D-large: gradient tăng nhiều bậc độ lớn trước khi phân kỳ](docs/report-figures/D-large-gradients.png)

Val 2,33% trên hình D-large là giá trị fallback khi chưa hoàn thành epoch đầu, không phải accuracy đo được của một checkpoint hữu hạn.

<details>
<summary>Hình bổ sung — M-Sigmoid, gradient biến mất</summary>

**Thấy gì → vì sao → đổi gì:** tỷ lệ gradient đầu/cuối 6,04e-5, val 4,65% → gradient co mạnh qua mạng sigmoid sâu → đối chiếu activation ReLU/Tanh cùng độ sâu và sigmoid một lớp.

![M-Sigmoid: gradient lớp đầu rất nhỏ so với lớp cuối](docs/report-figures/M-Sigmoid-gradients.png)

</details>

## 3. Cấu hình cuối và lý do
Chọn **H-smooth** theo accuracy val cao nhất trong lượt không phân kỳ, chạy lại thành `final` với offset 0. Chuỗi đối chứng: **A → B → C → G → H → I → L-smooth → H-smooth → final**. Không tự chọn checkpoint tốt nhất giữa epoch; labkit lưu epoch cuối. Hidden **[512]**, activation **relu**, optimizer **sgd**, lr **0.01**, momentum **0.9**, nesterov **False**, batch **128**, epochs **80**, dropout **0.3**, decay **0.0**, normalize **True**, scheduler **None**, noise **0.0**, smoothing **0.1**. Chuẩn hóa được A–B hỗ trợ; regularization, dung lượng, optimizer/lr và kỹ thuật bổ sung được đánh giá theo các đối chứng trong bảng, không mặc định từng thành phần đều có lợi độc lập. `momentum` chỉ được SGD/RMSProp dùng, Adam/AdamW bỏ qua khóa này.

Label smoothing dùng **q = (1 − ε)·onehot(y) + ε/43**, ε = 0,1: lớp đúng nhận 0,90233, mỗi lớp khác 0,002326; giảm mục tiêu xác suất tuyệt đối 1 để hạn chế quá tự tin. Đối chứng cùng 40 epoch: **I 92,3773% → L-smooth 92,7390%** (+0,3617 điểm). **H-smooth (80 epoch) 92,9457%** chỉ đổi số epoch so L-smooth (+0,2067 điểm); không quy lợi ích huấn luyện lâu hơn cho smoothing. Train 100% nhưng val 92,95% và val loss từ thấp nhất 0,496 lên 0,533 vẫn cho thấy khoảng cách tổng quát hóa; smoothing không xóa overfit.

Ba lượt tốt nhất (không tính replay final): H-smooth 92.95%, L-smooth 92.74%, L-combine 92.64%. Ba lượt tệ nhất: D-large 2.33%, M-Sigmoid 4.65%, A 45.45%. Lớp yếu: 40 Roundabout mandatory (F1=0.0%, recall=0.0%); 19 Dangerous curve left (F1=46.5%, recall=33.3%). STOP recall **98.89%**. Cặp nhầm nhiều nhất: **Dangerous curve left → Slippery road (20 ảnh)**. Những con số này mô tả lỗi; chưa đủ tách nguyên nhân ít dữ liệu, HOG hay chất lượng ảnh.

## 4. Điều chưa chắc và tái lập
Ba seed của **C** dao động **90.70–91.65%**, std **0.411 điểm phần trăm**; chưa đo nhiễu seed của cấu hình cuối. L-noise 92,48%, L-combine 92,64%, L-smooth 92,74% và H-smooth 92,95% chênh nhau khoảng **0,10–0,47 điểm phần trăm**, cùng bậc với std đo trên C. Đây chỉ là mốc tham khảo, chưa phải vùng nhiễu đã xác lập cho các cấu hình này; chưa đủ kết luận kỹ thuật nào tốt hơn một cách ổn định.

H-smooth được chọn vì có val cao nhất trong **31 lượt chính** (bao gồm lượt `final` chạy lại). Việc chọn nhiều lần trên cùng val có nguy cơ quá thích nghi, nên val của bản được chọn **có thể cao hơn test**; đây là suy đoán về sai lệch lựa chọn, không phải kết quả đo trên test. `train_acc` trong log chỉ đo trên 3000 ảnh cố định. Train loss có dropout/noise/smoothing còn val loss không có, nên không diễn giải khoảng cách loss như hai phép đo hoàn toàn giống nhau.

Kiểm tra tái huấn luyện trong tiến trình riêng cho trọng số khớp bitwise, sai khác tối đa **0.0**; thống kê chuẩn hóa và fingerprint khớp, với seed và offset 0 giữ nguyên; fingerprint khởi tạo `14dad2ec766dffd2`. Tái lập bitwise chỉ được kiểm trong cùng môi trường (Python 3.10, PyTorch 2.14.1+cpu, CPU 2 luồng). Chưa kiểm ở phiên bản PyTorch khác, kết quả có thể lệch nhẹ. Đây là kiểm tra tại máy, chưa phải `grade.py --reproduce` của coach. Không sửa `labkit`, split hay dữ liệu; checkpoint nạp lại cho cùng toàn bộ nhãn val.

## 5. Nếu có thêm 30 phút
**Một thí nghiệm dự kiến, chưa chạy:** tham chiếu **H-smooth**, chỉ đổi khóa `label_smoothing` từ **0,1 → 0,2**; giữ nguyên mọi khóa khác, seed và offset 0. **Dự đoán val: 92,9% ± 0,4 điểm phần trăm**, là dự đoán cho kế hoạch, không phải số đã đo hay khoảng tin cậy. Mốc dự đoán dựa trên H-smooth 92,95%; biên chỉ tham khảo std 0,411 điểm đã đo trên C. Smoothing mạnh hơn có thể giảm quá tự tin nhưng cũng có thể làm mất tín hiệu phân biệt, nên dự đoán kết quả gần mốc hiện tại thay vì chắc chắn tăng. Nếu thực hiện sau này, ghi `L.predict(...)` trước khi chạy; không chọn lại tham số theo test. Trong lần chỉnh báo cáo này không chạy thí nghiệm.

<details>
<summary>Bảng đầy đủ mọi thí nghiệm — tham chiếu, dự đoán, kết quả và hiện tượng</summary>

| Lượt | Tham chiếu | Thay đổi | Đoán % | Val % | Hiện tượng | Vì sao / bằng chứng |
|---|---|---|---:|---:|---|---|
| A | BASE | Khởi điểm | 45.00 | 45.45 | underfit | Dựa trên example A=45,1%; chưa chuẩn hóa, SGD thuần nên học chậm. Loss train 3.65→1.99, val 3.55→2.14. |
| B | A | normalize=true | 89.00 | 88.79 | ổn | Dựa example B=89,5%; căn giữa và chia std từ train giúp gradient học nhanh hơn. Loss train 2.63→0.201, val 2.03→0.438. |
| C | B | momentum=0.9 | 90.50 | 91.45 | ổn | B đã đạt gần89%; momentum giúp tích lũy hướng gradient và hội tụ nhanh hơn. Loss train 0.982→0.00861, val 0.454→0.285. |
| D-small | C | lr=0.0001 | 53.00 | 51.52 | underfit | Theo ví dụ lr nhỏ có val52,9%; bước học giảm100 lần nên underfit trong10epoch. Loss train 3.65→1.84, val 3.56→2.03. |
| D-large | C | lr=0.5 | 2.30 | 2.33 | phân kỳ; gradient nổ | Lr gấp50 C cùng momentum0,9 dễ nổ sớm; nếu trước epoch đầu, log dùng mức đoán ngẫu nhiên2,33%. Đây là dự đoán có bất định lớn. |
| E | C | optimizer="adam" | 89.00 | 85.06 | overfit | Giữ lr0,01 của SGD; Adam thích nghi nhanh nhưng lr này khá lớn, dự đoán val thấp hơn C và có thể dao động. Loss train 0.519→0.287, val 2.16→12.7. |
| F | C | batch_size=512 | 88.50 | 91.19 | ổn | Batch gấp4 làm số bước mỗi epoch giảm4 lần tại cùng lr; dự đoán hội tụ chậm hơn C. Loss train 2.35→0.0649, val 1.46→0.314. |
| F-lr | F | lr=0.04 | 90.50 | 91.42 | ổn | Giữ batch512, tăng lr4 lần theo heuristic bù số cập nhật; dự đoán gần C nhưng có nguy cơ dao động. Loss train 1.33→0.0083, val 0.492→0.292. |
| E-lr | E | lr=0.001 | 91.50 | 91.24 | ổn | E lr0,01 dao động và overfit; giảm10 lần để bước Adam ổn định hơn, dự đoán quay về gần C. Loss train 0.554→0.000942, val 0.347→0.316. |
| G | C | hidden=[512] | 92.00 | 91.42 | ổn | C train100% nhưng val91,45%; tăng độ rộng có thể học đặc trưng tốt hơn, dự đoán lợi ích nhỏ. Loss train 0.933→0.0077, val 0.434→0.276. |
| H | G | epochs=40 | 92.00 | 91.73 | ổn | Giữ kiến trúc G, kéo dài40epoch; train có thể đã bão hòa, val dự đoán chỉ tăng nhẹ và val loss có thể tăng lại. Loss train 0.933→0.00123, val 0.434→0.29. |
| M-base | C | hidden=[256] | 91.50 | 91.09 | ổn | C đạt91,45%; đổi rộng128 thành256 để có mốc cùng độ rộng trước khi tăng độ sâu. Loss train 0.96→0.00804, val 0.452→0.289. |
| M-ReLU | M-base | hidden=[256,256,256,256,256,256] | 80.00 | 82.14 | overfit | Giữ rộng256 nhưng tăng1 lên6lớp; dựa ví dụ mạng sâu ReLU80,6%, dự đoán khó tối ưu hơn mạng nông. Loss train 3.63→0.0545, val 3.56→1.09. |
| M-Sigmoid | M-ReLU | activation="sigmoid" | 5.40 | 4.65 | không học được; gradient biến mất | Giữ nguyên6lớp256; đạo hàm sigmoid tối đa0,25 có thể làm gradient đầu vào teo mạnh, gần mức lớp đông nhất. Loss train 3.51→3.5, val 3.59→3.57. |
| M-Tanh | M-ReLU | activation="tanh" | 85.00 | 87.24 | overfit | Tanh có đạo hàm tối đa1 và tâm0, dự đoán tốt hơn sigmoid sâu nhưng có thể overfit. Loss train 2.74→0.0106, val 1.77→0.589. |
| E-AdamW | E-lr | optimizer="adamw" | 91.24 | 91.24 | ổn | Weight_decay vẫn0 nên AdamW dự đoán gần Adam91,24%; lợi ích decoupled decay chưa được kiểm tra ở lượt này. Loss train 0.554→0.000942, val 0.347→0.316. |
| E-RMSprop | E-lr | optimizer="rmsprop" | 89.00 | 87.67 | overfit | Giữ lr0,001 và momentum0,9; RMSprop đổi chuẩn hóa gradient, dự đoán gần89% với bất định về dao động. Loss train 1.6→0.24, val 2.63→8.02. |
| I | H | dropout=0.3 | 92.50 | 92.38 | ổn | H train100% val91,73%; dropout0,3 có thể giảm đồng thích nghi và tăng val khoảng1điểm. Loss train 0.978→0.0022, val 0.441→0.277. |
| J | I | weight_decay=0.0005 | 92.70 | 92.33 | ổn | Giữ dropout0,3 của I, thêm decay nhẹ; kỳ vọng tăng nhỏ hoặc tương đương, không giả định chắc chắn tốt hơn. Loss train 0.979→0.00631, val 0.444→0.261. |
| M-shallow-sigmoid | M-base | activation="sigmoid" | 91.00 | 91.81 | ổn | Theo tài liệu sigmoid1lớp vẫn học được; so M-Sigmoid6lớp, dự đoán gần91% và gradient không teo qua nhiều lớp. Loss train 2.2→0.108, val 1.57→0.342. |
| G-two | J | hidden=[512,256] | 92.80 | 92.38 | ổn | I đã có lợi ích dropout; thêm một lớp có thể học tổ hợp HOG tốt hơn nhưng có nguy cơ overfit, kỳ vọng cải thiện nhỏ. Loss train 1.72→0.00762, val 0.678→0.28. |
| K | I | scheduler="cosine" | 92.70 | 92.12 | ổn | I92,38%; giảm lr dần ở cuối có thể tinh chỉnh quyết định, dự đoán tăng nhỏ, giữ nguyên40epoch và mọi tham số khác. Loss train 0.978→0.00477, val 0.441→0.269. |
| L-noise | I | input_noise=0.1 | 92.60 | 92.48 | ổn | I92,38%; nhiễu Gaussian std0,1 trên đặc trưng chuẩn hóa có thể làm mô hình bớt nhạy, dự đoán tăng nhẹ. Loss train 0.979→0.00239, val 0.439→0.275. |
| L-smooth | I | label_smoothing=0.1 | 93.00 | 92.74 | ổn | I train100%; smoothing0,1 hạn chế logit quá tự tin, kỳ vọng cải thiện generalization khoảng0,6điểm nhưng cần kiểm tra. Loss train 1.56→0.733, val 0.62→0.515. |
| X-AdamW | G-two | optimizer="adamw" | 91.00 | 52.97 | Tối ưu không ổn định; gradient lớn | Đọc curve chi tiết, không dùng nhãn heuristic: loss/accuracy xấu dần, gradient max 143,78 còn hữu hạn. Giữ lr0,01; dropout và decay có thể giảm overfit so E nhưng lr vẫn lớn cho AdamW, dự đoán gần91% với bất định cao. Loss train 1.21→1.75, val 1.08→1.97. |
| X-lr | X-AdamW | lr=0.001 | 93.00 | 90.65 | overfit | E-lr cải thiện khi giảm lr10lần; trên mạng512-256 có dropout/decay, kỳ vọng hội tụ ổn định và val khoảng93%. Loss train 0.601→0.0279, val 0.33→1.18. |
| X-cos | X-lr | scheduler="cosine" | 92.80 | 91.78 | overfit | X-lr val loss tăng lại và dao động; cosine giảm bước cuối có thể giảm overfit và phục hồi gần mức SGD92,74%. Loss train 0.601→0.00117, val 0.327→0.567. |
| G-wide-smooth | L-smooth | hidden=[1024] | 93.20 | 92.43 | ổn | L-smooth là mốc tốt nhất92,74%; tăng rộng một lớp trong giới hạn2M để học tổ hợp HOG phong phú hơn, dự đoán lợi ích nhỏ. Loss train 1.51→0.723, val 0.627→0.547. |
| H-smooth | L-smooth | epochs=80 | 93.10 | 92.95 | ổn | L-smooth đạt đỉnh tại epoch40 và tăng nhẹ cuối lượt; kéo dài80epoch có thể còn tăng vài phần mười, chưa chắc vượt nhiễu seed. Loss train 1.56→0.723, val 0.62→0.533. |
| L-combine | L-smooth | input_noise=0.1 | 92.90 | 92.64 | ổn | Smoothing riêng92,74%, noise riêng92,48%; kết hợp có thể tăng nhẹ nhưng cũng có thể quá regularize, giữ nguyên40epoch. Loss train 1.56→0.735, val 0.616→0.512. |
| final | H-smooth | Chạy lại nguyên cấu hình | 92.95 | 92.95 | ổn | Chạy lại đúng cấu hình đã chọn, cùng seed953256041, offset0; dự đoán trùng trong sai số làm tròn vì pipeline xác định. Loss train 1.56→0.723, val 0.62→0.533. |

Lý do dự đoán trước và quan sát chi tiết nằm trong `starter.ipynb` và `runs.csv`. Ba lượt seed bổ sung hiển thị ở mục 11 của notebook, không chọn seed để nộp. Các kết quả giữ nguyên kể cả lượt thất bại.
</details>
