# Kết quả thi chính thức — tự sinh bởi bench/dres_export.py

## Bảng đúng/sai theo đội

| Đội | KIS đúng | QA đúng | Lần nộp sai | TG trung bình tới đáp án đúng (s) |
|---|---|---|---|---|
| ChickenGuy | 15 | 6 | 9 | 142 |
| ♈♈Aries♈♈ | 15 | 6 | 27 | 128 |
| SangeRen | 14 | 6 | 11 | 75 |
| ramdomly | 14 | 6 | 22 | 138 |
| UIA | 14 | 6 | 26 | 167 |
| N2T | 13 | 6 | 31 | 173 |
| DSReborn | 14 | 5 | 33 | 126 |
| Matcha Latte | 12 | 6 | 17 | 131 |
| UIT-CueTrace | 12 | 6 | 21 | 129 |
| DonanChum | 10 | 6 | 30 | 166 |
| FriedRice | 9 | 6 | 42 | 116 |
| DoubleH | 9 | 6 | 53 | 161 |
| MiguelMiguel | 8 | 6 | 35 | 138 |
| Pandora | 7 | 6 | 19 | 152 |
| Solo | 8 | 5 | 21 | 160 |
| **RongChoiw** | 7 | 6 | 34 | 123 |

## Từng câu — RongChoiw so với các đội

| Câu | Truy vấn gốc (BTC) | Đội đúng | Nhanh nhất | Trung vị | RongChoiw | Lần sai |
|---|---|---|---|---|---|---|
| KIS01 | Luca and Linh is cooking | 2/16 | SangeRen 106s | 142s | ❌ | 2 |
| KIS02 | Ảnh có 10 người | 10/16 | Matcha Latte 37s | 155s | — không nộp | 0 |
| KIS03 | Stevan mặc áo xanh đang nấu ăn 1 mình | 11/16 | ♈♈Aries♈♈ 59s | 93s | ❌ | 3 |
| QA01 | Đáp án: 3 | 15/16 | SangeRen 70s | 229s | ✅ 229s | 2 |
| KIS04 | 5 people | 5/16 | DSReborn 181s | 203s | ❌ | 1 |
| KIS05 | 2 man | 8/16 | ramdomly 80s | 217s | ❌ | 6 |
| QA02 | Đáp án: 2 | 16/16 | ♈♈Aries♈♈ 10s | 22s | ✅ 28s | 0 |
| KIS06 | luca đang sửa camera | 16/16 | FriedRice 17s | 28s | ✅ 23s | 0 |
| KIS07 | Tien and Klaus is opening the fridge | 14/16 | SangeRen 58s | 182s | ✅ 117s | 2 |
| KIS08 | bức ảnh cuối thầy Linh rửa chén | 11/16 | N2T 80s | 162s | ✅ 162s | 1 |
| QA03 | Đáp án: 4 | 16/16 | DoubleH 18s | 82s | ✅ 60s | 1 |
| KIS09 | 1 mã qr code | 16/16 | DSReborn 30s | 42s | ✅ 43s | 0 |
| KIS10 | Nước cam hộp hay nước cam chai nhựa | 13/16 | Pandora 46s | 90s | ❌ | 2 |
| QA04 | Đáp án: 4 | 16/16 | SangeRen 26s | 55s | ✅ 143s | 1 |
| KIS11 | ảnh kỹ thuật số | 15/16 | DoubleH 57s | 66s | ✅ 62s | 0 |
| KIS12 | 3 người trong hình, florian đứng bên phải onanong đang nấu | 11/16 | DSReborn 95s | 224s | ✅ 131s | 0 |
| KIS13 | 1 cái đĩa cheese màu cam | 10/16 | N2T 72s | 179s | ❌ | 4 |
| QA05 | Đáp án: 3 | 15/16 | SangeRen 66s | 327s | ✅ 377s | 4 |
| KIS14 | bjorn mang 1 cái khăn | 15/16 | N2T 130s | 165s | ✅ 166s | 0 |
| KIS15 | cái ấm trà vừa được lau chùi và bỏ sang bàn bên cạnh túi trà | 9/16 | ChickenGuy 148s | 167s | ❌ | 3 |
| KIS16 | florian cầm 1 trái dứa | 15/16 | SangeRen 58s | 100s | ❌ | 1 |
| QA06 | Đáp án: 8 | 16/16 | DonanChum 30s | 85s | ✅ 64s | 1 |

## Các lần nộp của RongChoiw

KIS: 'lệch' = cùng giờ với đáp án gần nhất thì lệch bao nhiêu frame (≈ giây); khác giờ thì ghi giờ đáp án.

- **KIS01** (đáp án: 20_54, 20_68, 20_74)
  - 30s: `20_2923` → WRONG — cùng giờ 20, lệch 2849 frame
  - 69s: `12_422` → WRONG — sai giờ (đáp án ở giờ 20)
- **KIS03** (đáp án: 09_198, 09_238, 09_255, 09_267, 09_284, 09_293 …)
  - 69s: `14_680` → WRONG — sai giờ (đáp án ở giờ 09)
  - 133s: `14_605` → WRONG — sai giờ (đáp án ở giờ 09)
  - 190s: `09_2018` → WRONG — cùng giờ 09, lệch 1256 frame
- **QA01** (đáp án: Answer: 3)
  - 209s: `2` → WRONG
  - 225s: `5` → WRONG
  - 229s: `3` → CORRECT
- **KIS04** (đáp án: 08_3472)
  - 143s: `19_2842` → WRONG — sai giờ (đáp án ở giờ 08)
- **KIS05** (đáp án: 15_2164, 15_2165)
  - 87s: `09_2984` → WRONG — sai giờ (đáp án ở giờ 15)
  - 158s: `20_799` → WRONG — sai giờ (đáp án ở giờ 15)
  - 175s: `20_879` → WRONG — sai giờ (đáp án ở giờ 15)
  - 229s: `12_2692` → WRONG — sai giờ (đáp án ở giờ 15)
  - 296s: `14_208` → WRONG — sai giờ (đáp án ở giờ 15)
  - 297s: `15_2021` → WRONG — cùng giờ 15, lệch 143 frame
- **QA02** (đáp án: Answer: 2)
  - 28s: `2` → CORRECT
- **KIS06** (đáp án: 20_3449)
  - 23s: `20_3449` → CORRECT — cùng giờ 20, lệch 0 frame
- **KIS07** (đáp án: 09_2868, 09_2873)
  - 32s: `08_353` → WRONG — sai giờ (đáp án ở giờ 09)
  - 89s: `09_990` → WRONG — cùng giờ 09, lệch 1878 frame
  - 117s: `09_2868` → CORRECT — cùng giờ 09, lệch 0 frame
- **KIS08** (đáp án: 19_3449)
  - 116s: `19_3322` → WRONG — cùng giờ 19, lệch 127 frame
  - 162s: `19_3449` → CORRECT — cùng giờ 19, lệch 0 frame
- **QA03** (đáp án: Answer: 4)
  - 44s: `3` → WRONG
  - 60s: `4` → CORRECT
- **KIS09** (đáp án: 08_353)
  - 43s: `08_353` → CORRECT — cùng giờ 08, lệch 0 frame
- **KIS10** (đáp án: 08_1841, 08_1843)
  - 107s: `19_2731` → WRONG — sai giờ (đáp án ở giờ 08)
  - 264s: `16_2899` → WRONG — sai giờ (đáp án ở giờ 08)
- **QA04** (đáp án: Answer: 4)
  - 109s: `1` → WRONG
  - 143s: `4` → CORRECT
- **KIS11** (đáp án: 08_102, 08_104, 08_12, 08_122, 08_124, 08_126 …)
  - 62s: `08_90` → CORRECT — cùng giờ 08, lệch 0 frame
- **KIS12** (đáp án: 19_747, 19_806)
  - 131s: `19_806` → CORRECT — cùng giờ 19, lệch 0 frame
- **KIS13** (đáp án: 13_2686)
  - 176s: `08_1387` → WRONG — sai giờ (đáp án ở giờ 13)
  - 188s: `13_2610` → WRONG — cùng giờ 13, lệch 76 frame
  - 238s: `08_1901` → WRONG — sai giờ (đáp án ở giờ 13)
  - 304s: `13_2226` → WRONG — cùng giờ 13, lệch 460 frame
- **QA05** (đáp án: Answer: 3)
  - 172s: `2` → WRONG
  - 297s: `4` → WRONG
  - 304s: `5` → WRONG
  - 358s: `1` → WRONG
  - 377s: `3` → CORRECT
- **KIS14** (đáp án: 15_365, 15_372, 15_373, 15_385)
  - 166s: `15_365` → CORRECT — cùng giờ 15, lệch 0 frame
- **KIS15** (đáp án: 15_1819)
  - 224s: `17_2347` → WRONG — sai giờ (đáp án ở giờ 15)
  - 262s: `17_1968` → WRONG — sai giờ (đáp án ở giờ 15)
  - 292s: `15_0` → WRONG — cùng giờ 15, lệch 1819 frame
- **KIS16** (đáp án: 20_848)
  - 151s: `20_2015` → WRONG — cùng giờ 20, lệch 1167 frame
- **QA06** (đáp án: Answer: 8)
  - 64s: `8` → CORRECT
  - 303s: `12` → WRONG
