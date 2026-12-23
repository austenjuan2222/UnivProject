# 修過的 bug 與屬性測試對照表（2026-12-23）

把 git 歷史、`docs/review/`、README 裡修過的 bug 翻出來，歸成 119 條規則，涵蓋 99 個修正 commit；同一類的 bug 合寫一條。
每條用 Hypothesis 隨機產生大量輸入（多數 100 組），檢查「不管輸入是什麼都要成立」的性質，不是只重跑當初那一個案例。

**驗證方式**：在程式副本裡把舊 bug 一個個放回去（162 種改法；程式後來重構過，所以是照當初的問題改出等效的錯誤，不是逐字還原），對應的測試都會失敗；每條規則至少試過一種。

執行：`python -m pip install hypothesis`（只有第一次；免費、開源、約 1.5 MB）→ `python -m pytest tests/test_props_guard.py`，或 `python -m pytest` 全部跑。

## 寫測試時新抓到、已修正的 3 個

| 位置 | 問題 | 修正 |
|---|---|---|
| `guard.py` `npy_header` | 上傳的 npy 標頭放 NUL 字元、怪鍵或極深巢狀時丟出沒接住的例外；**不需要金鑰**就能弄當整輪 | 任何解析例外都當成格式錯誤，只拒絕那一份 |
| `web-vercel/api/_lib/tdx.py` | TDX 回應只檢查壓縮前的大小，解壓後沒有上限（和 95987e2 同類） | 解壓也套同一個上限 |
| `scripts/forecast_page.html` | 「0 分前／0 分後」只在雲端網頁修過，桌機版網頁還在 | 改成同一種算法 |

雲端網頁的程式改了但**沒有重新部署**。

## 伺服器聚合閘道（`tests/test_props_guard.py`）

- 非 ASCII 的 HMAC 標籤讓 compare_digest 丟例外，不用金鑰就能弄當整輪。  
  `test_any_text_tag_is_rejected_without_crashing`｜修正：391444b｜放回舊 bug：1 種，都抓到
- auth 紀錄少了 tag、型別不對，或多塞別的紀錄，驗簽前就讓伺服器當掉。  
  `test_missing_tag_or_extra_records_never_crash`｜修正：9d8c18c｜放回舊 bug：2 種，都抓到
- 指標改用 ConfigRecord 放字串（"1.0"）：float() 過得了、int() 卻當掉。  
  `test_config_record_as_metrics_is_rejected`｜修正：e3c2575｜放回舊 bug：1 種，都抓到
- 簽得過 HMAC 的列表型指標，寫紀錄時 float([..]) 讓整輪當掉。  
  `test_list_metrics_are_rejected_even_when_signed`｜修正：28da2dc、595a218｜放回舊 bug：1 種，都抓到
- 計數欄位放 NaN、inf、小數或天文數字：int() 丟例外，或把紀錄的平均變成 NaN。  
  `test_any_count_metric_value_never_crashes_or_corrupts_log`｜修正：b6edcee、f72a726｜放回舊 bug：1 種，都抓到
- 評估回覆的計數欄位（num-jam、ft-diverged…）同樣不能弄當紀錄。  
  `test_any_eval_count_value_never_crashes`｜修正：f72a726、b6edcee｜放回舊 bug：1 種，都抓到
- 簽的是第 1 輪、指標卻自報別輪：紀錄會寫進錯的那一輪。  
  `test_self_reported_round_must_match`｜修正：91917b3｜放回舊 bug：1 種，都抓到
- 多簽或少簽一個欄位，Flower 的 FedAvg 就中止整次訓練。  
  `test_one_reply_with_different_metric_keys_is_dropped`｜修正：28da2dc、7134c34｜放回舊 bug：1 種，都抓到
- 「最多但沒過半」的欄位集合也被記成下一輪同票的參考；攻擊者可藉此接管多數決。  
  `test_metric_key_vote_only_remembers_real_majorities`｜修正：e96d570｜放回舊 bug：1 種，都抓到
- 過半回覆都漏掉聚合用的權重欄位：多數決把它們留下，加權平均時整輪當掉。  
  `test_missing_weight_field_never_aborts_even_when_majority`｜修正：caaea88｜放回舊 bug：1 種，都抓到
- client-level DP 靠每台權重相同；自報別的 unit-weight 就能放大自己。  
  `test_unit_weight_can_only_be_one`｜修正：f65a58b、3bda034｜放回舊 bug：1 種，都抓到
- 含 NaN／inf 或形狀不符的更新讓全域模型變 NaN，或讓聚合當掉。  
  `test_nonfinite_or_misshaped_update_only_hurts_itself`｜修正：c4cfb54、5f3a339｜放回舊 bug：1 種，都抓到
- float64 的更新排第一時，全域模型整個變 float64，下一輪所有 VD 都拒收。  
  `test_global_model_dtype_never_changes`｜修正：91917b3｜放回舊 bug：1 種，都抓到
- 自報天文數字的筆數，在 FedAvg 下等於一台蓋過所有人。  
  `test_self_reported_sample_count_cannot_take_over`｜修正：c4cfb54、5f3a339｜放回舊 bug：1 種，都抓到
- 簽章照名稱、DP 裁剪與平均卻照位置：合法 VD 只重排參數就能讓裁剪錯位或當掉。  
  `test_parameter_key_order_does_not_matter`｜修正：7ef846c｜放回舊 bug：1 種，都抓到
- client-level DP 的雜訊人數沒跟著被擋掉的回覆、加權欄位走：ε 低估，或被虛報筆數放大。  
  `test_dp_noise_matches_the_weights_actually_used`｜修正：4a97b15、7ef846c、bb6fc21｜放回舊 bug：1 種，都抓到
- 送回原封不動的全域模型（或小到平方後變 0 的差值），DP 裁剪算 C／0 讓整輪中止。  
  `test_zero_length_update_never_divides_by_zero`｜修正：b49199e｜放回舊 bug：1 種，都抓到
- Flower 的自適應裁剪往反方向調，而且雜訊用「更新後」的 C（C 縮小時雜訊不足）。  
  `test_adaptive_clip_moves_toward_the_median`｜修正：b49199e｜放回舊 bug：2 種，都抓到
- 只剩 0 筆測試資料的回覆時，本地 MAE 的加權平均除以零。  
  `test_zero_test_samples_do_not_divide_by_zero`｜修正：e96d570｜放回舊 bug：1 種，都抓到
- 紀錄程式遇到缺欄位（或 MSE 為負）的回覆就丟例外，整個伺服器跟著停。  
  `test_logger_survives_missing_or_weird_fields`｜修正：5f3a339｜放回舊 bug：1 種，都抓到
- 稽核紀錄在其他檢查之前就寫：HMAC 對、後來被擋掉的更新仍記成「採用」。  
  `test_audit_accepted_equals_what_was_averaged`｜修正：1013052｜放回舊 bug：1 種，都抓到
- 指標（含加權用的 num-examples）沒簽進 HMAC，中間人改它就能蓋過全部或讓紀錄失真。  
  `test_changing_any_metric_breaks_the_tag`｜修正：7516985｜放回舊 bug：1 種，都抓到
- 用自己拼的字串序列化指標：把兩個欄位併成一個名稱，序列化剛好一樣，簽章仍有效。  
  `test_metric_serialisation_is_unambiguous`｜修正：9d8c18c｜放回舊 bug：1 種，都抓到
- 重送評估回覆（或同一節點用別的編號再送）能讓一台 VD 在平均裡算好幾次。  
  `test_each_node_counts_once_in_evaluation`｜修正：9d8c18c｜放回舊 bug：1 種，都抓到
- 一百多 bytes 的 npy 標頭謊報形狀，np.load 先配置 4 TB；還有負維度、乘積溢位、字串型別。  
  `test_npy_header_is_trusted_only_when_the_bytes_are_really_there`｜修正：1801ba3、9b1dd37、95987e2｜放回舊 bug：3 種，都抓到
- 反面：誠實 VD 送的任何形狀都不能被標頭檢查誤擋。  
  `test_honest_arrays_always_pass_the_header_check`｜修正：1801ba3｜放回舊 bug：1 種，都抓到
- 上傳與評估回覆的謊報標頭：在算 HMAC 之前就要擋，不能弄當整輪。  
  `test_lying_header_in_an_upload_only_rejects_that_upload`｜修正：1801ba3｜放回舊 bug：1 種，都抓到
- 金鑰跨執行沿用、簽章沒綁執行編號：上一次執行同一輪的更新可以重送進這次。  
  `test_update_from_another_run_is_refused`｜修正：454f54c｜放回舊 bug：1 種，都抓到
- 串通偵測遇到形狀不符的更新就當掉；含 NaN 的會汙染累積分數，之後誰都抓不到。  
  `test_collusion_filter_ignores_malformed_updates`｜修正：abfefed｜放回舊 bug：1 種，都抓到
- 安全聚合指標的 NaN、列表、31.5、1e308：int(float()) 或加總溢位讓整輪當掉。  
  `test_accepted_secagg_metrics_are_safe_to_sum`｜修正：60ebd1e、3427b50｜放回舊 bug：1 種，都抓到
- 16 位元環要用負的小數位數，指標檢查卻只收非負：誠實 VD 每輪全部被拒。  
  `test_every_frac_bits_the_server_allows_is_accepted`｜修正：f30322d｜放回舊 bug：1 種，都抓到

## 身分、金鑰與撤銷（`tests/test_props_identity.py`）

- 已綁定的誠實 VD 曾能被「拿偷來的金鑰、從別的節點搶先送」擋掉；冒用者的更新也不能進平均。  
  `test_bound_vd_can_never_be_blocked_or_impersonated`｜修正：a14c052、49b5295｜放回舊 bug：2 種，都抓到
- 被拒絕的訊息也留下綁定：攻擊者不必有金鑰，就能先把別人的編號綁到自己的節點。  
  `test_rejected_messages_leave_no_binding`｜修正：c3d40ec｜放回舊 bug：1 種，都抓到
- 還沒綁的編號同輪被多個節點搶：先到的贏；同一節點重送的更新被平均算好幾次。  
  `test_contested_new_id_goes_to_nobody_and_each_node_counts_once`｜修正：c3d40ec、49b5295｜放回舊 bug：2 種，都抓到
- 撤銷後的 VD（或偷到它金鑰的人）從哪個節點送都不收；沒開驗證時撤銷沒有效果，要報錯而不是假裝成功。  
  `test_revoked_vd_never_returns`｜修正：5c45946｜放回舊 bug：1 種，都抓到
- 每台各自的隨機金鑰（曾由一把主密鑰導出）；撤銷寫進檔案、刪掉舊金鑰； 輪替打錯編號不能多出新身分、不能動到表格。  
  `test_key_store_invariants_under_any_sequence_of_operations`｜修正：b558e92、7406f2c、c1ad6d4｜放回舊 bug：2 種，都抓到
- 簽發紀錄缺漏、NaN、天文數字、在未來：一律當過期；啟動時剛好跨過期限的也要在第一輪移除。  
  `test_bad_or_old_issue_dates_fail_closed`｜修正：21ad907、b5fac9f｜放回舊 bug：1 種，都抓到
- 舊金鑰沒有簽發紀錄時被當成剛簽發：每次重開伺服器都自動延期。  
  `test_reprovisioning_never_extends_an_old_key`｜修正：21ad907｜放回舊 bug：1 種，都抓到
- 有效期限只在啟動時檢查：執行到一半到期的金鑰一直能用到重開。  
  `test_keys_that_expire_mid_run_stop_working`｜修正：b5fac9f｜放回舊 bug：1 種，都抓到
- 換伺服器金鑰寫到一半當掉：公告的公鑰和手上的私鑰對不上，所有 VD 從此拒收。  
  `test_server_rotation_survives_a_crash_at_any_step`｜修正：b2c9ae7｜放回舊 bug：1 種，都抓到
- 金鑰鏈任何一段被改過，VD 都要拒絕，而且不能把假公鑰寫進釘住的 server.pub。  
  `test_tampered_key_chain_is_never_accepted`｜修正：b2c9ae7｜放回舊 bug：1 種，都抓到
- VD 跟上新公鑰後沒存下來：偷到舊私鑰的人能從舊公鑰另接一條鏈，讓 VD 改信他。  
  `test_stolen_old_server_key_cannot_fork_the_chain`｜修正：3349c2e｜放回舊 bug：1 種，都抓到

## 惡意更新檢查與穩健聚合（`tests/test_props_validation.py`）

- 最後一組併進前一組時寫錯位置，整組更新沒被檢查就放行。  
  `test_grouping_never_loses_or_repeats_an_update`｜修正：ce13adc｜放回舊 bug：1 種，都抓到
- 分組要保密，紀錄卻寫出每台的組分數或被拒編號，等於公開分組。  
  `test_secret_groups_never_leak_membership`｜修正：32c98a6、3857025｜放回舊 bug：1 種，都抓到
- 份數不夠分組、退回個別檢查時沒更新 last_scores，紀錄到上一輪的分數。  
  `test_small_rounds_still_update_last_scores`｜修正：32c98a6｜放回舊 bug：1 種，都抓到
- 用自報編號當鍵：同一編號送一好一壞兩份，只檢查到其中一份，壞的混進平均。  
  `test_duplicate_id_cannot_shadow_a_bad_update`｜修正：a3a5296｜放回舊 bug：1 種，都抓到
- 跨輪記憶模式下，同一編號同輪送兩份不同內容要全部拒絕，歷史只記一筆。  
  `test_every_message_of_a_duplicated_id_is_rejected`｜修正：4110882、2ef3f74｜放回舊 bug：1 種，都抓到
- 網路重送一模一樣的更新，被當成「同編號兩份」，誠實 VD 被拒絕。  
  `test_network_resend_of_identical_update_is_harmless`｜修正：39c8120｜放回舊 bug：1 種，都抓到
- 歷史用「第幾份訊息」當鍵，回覆順序一變就記到別台；好的一輪記成負分，可以抵銷之後的壞分。  
  `test_history_follows_the_vd_and_stays_within_bounds`｜修正：b0f9694｜放回舊 bug：2 種，都抓到
- 分組記憶用絕對門檻、永久排除：誠實 VD 碰巧常和攻擊者同組就回不來；讓模型輸出 NaN 的反而沒被記。  
  `test_group_memory_bans_only_repeat_offenders`｜修正：2ef3f74、95987e2｜放回舊 bug：2 種，都抓到
- 再犯期限加倍；期滿清掉紀錄重新觀察；乾淨 8 輪後之前的紀錄不再加重。  
  `test_bans_double_expire_and_are_forgiven`｜修正：2ef3f74、95987e2｜放回舊 bug：2 種，都抓到
- 某類路段這輪不到 3 份、判斷不了就直接放行：躲進小類別就不受檢查。  
  `test_tiny_stratum_is_not_exempt_from_checking`｜修正：ff605f7｜放回舊 bug：1 種，都抓到
- 順暢分數是 NaN 的被放行；大家順暢誤差幾乎一樣時 MAD≈0，好一點點就被放大成可疑。  
  `test_contrast_rejects_broken_free_flow_but_not_tiny_differences`｜修正：1600f4f｜放回舊 bug：2 種，都抓到
- 攻擊者一直送「沒有變化」的更新，把長度中位數拉到 0，誠實 VD 全部被縮小。  
  `test_zero_updates_cannot_drag_the_norm_cap_down`｜修正：7876caf｜放回舊 bug：1 種，都抓到
- 有 VD 斷線後仍用原定人數：Multi-Krum 連惡意更新一起挑進來，或前提不成立還照樣聚合。  
  `test_krum_family_recomputes_limits_after_dropout`｜修正：3596a48｜放回舊 bug：2 種，都抓到
- byzantine-f 不足以成立時要在設定階段就報錯，不是跑到一半。  
  `test_impossible_byzantine_settings_fail_at_startup`｜修正：7a5994a｜放回舊 bug：1 種，都抓到

## 安全聚合（`tests/test_props_secagg.py`）

- 斷線、缺席、復原沉默混在一起時，只能是「正確的平均」或「這輪作廢」，不能默默算錯。  
  `test_any_mix_of_dropouts_gives_the_exact_average_or_nothing`｜修正：4b46bab、9cd68bd、12b4a7b｜放回舊 bug：2 種，都抓到
- 公告／一致性／復原回覆的編號放 inf：int() 丟 OverflowError，整輪當掉。  
  `test_nonfinite_ids_in_any_phase_never_crash`｜修正：e70bb24、a02a355｜放回舊 bug：3 種，都抓到
- 公告的欄位沒限制長度：一台 VD 塞超大內容，伺服器存下來再轉發給所有人；字串型別則讓伺服器當掉。  
  `test_odd_sized_advertise_messages_are_ignored`｜修正：46c714a｜放回舊 bug：1 種，都抓到
- 一致性回合的 MAC 長度不對也要忽略那台，不能轉發。  
  `test_odd_sized_consistency_macs_are_ignored`｜修正：46c714a｜放回舊 bug：1 種，都抓到
- 金鑰到期的 VD 仍列進公告名單，每輪被當成斷線白做復原；冒用別人編號搶先公告，真的那台拿不到公鑰。  
  `test_advertise_admits_only_valid_and_correctly_bound_vds`｜修正：5ad2d34｜放回舊 bug：2 種，都抓到
- 有人在復原時交錯的份：還原出錯的種子，全域模型被默默加上一大坨雜訊。  
  `test_wrong_recovery_shares_never_give_a_wrong_model`｜修正：4b46bab｜放回舊 bug：2 種，都抓到
- VD 和伺服器的 VD 數、環寬度、小數位數不一致：遮罩對不上或溢位，得到錯的模型。  
  `test_mismatched_settings_void_the_round`｜修正：2ffedcd｜放回舊 bug：1 種，都抓到
- 種子沒綁執行編號：上一次執行交出的種子能解開這次同一輪的遮罩。  
  `test_every_seed_is_unique_to_its_run_and_round`｜修正：9075699｜放回舊 bug：2 種，都抓到
- 復原請求沒簽章（或沒綁執行編號）：中間人假造「某台斷線」就能解開它已送達的遮罩。  
  `test_recovery_signature_binds_round_run_and_list`｜修正：0a19d5d、9075699｜放回舊 bug：1 種，都抓到
- VD 收到沒有伺服器簽章的復原請求，一律不交出任何種子，也不能耗掉這輪唯一一次回答。  
  `test_vd_answers_only_requests_signed_by_the_server`｜修正：0a19d5d｜放回舊 bug：1 種，都抓到
- 復原種子明文上傳、沒有完整性：改一個位元就默默算錯遮罩，毀掉全域模型。  
  `test_sealed_seed_tampering_is_always_noticed`｜修正：ee47b54｜放回舊 bug：2 種，都抓到
- 收到卻被拒絕的更新被當成斷線：基本版交出它的成對種子，等於讓伺服器解開它。  
  `test_seeds_are_never_requested_for_a_received_but_rejected_update`｜修正：ade4709｜放回舊 bug：1 種，都抓到
- 浮點數硬轉、寬度由上傳方決定、少一個陣列或形狀不同被廣播：都會默默得到錯的平均。  
  `test_only_the_configured_ring_and_layout_is_unmasked`｜修正：2ffedcd、f7b463b｜放回舊 bug：2 種，都抓到
- HMAC 先把整數轉 float32：uint32 的低位元、uint16／uint32 的差別都沒簽到，中間人能改。  
  `test_integer_hmac_covers_every_bit_and_the_type`｜修正：f7b463b｜放回舊 bug：2 種，都抓到
- 竄改模擬把 uint32 變成 float32 又用錯單位：攻擊實驗測到的是「型別不符」，不是竄改被 HMAC 擋下。  
  `test_simulated_tampering_keeps_the_ring_type`｜修正：2ffedcd｜放回舊 bug：1 種，都抓到
- 重送同一輪的訓練請求會重設「每輪只回答一次復原」：惡意伺服器能拿兩份名單問兩次。  
  `test_each_round_is_masked_at_most_once`｜修正：4b46bab｜放回舊 bug：1 種，都抓到
- 伺服器跳著選輪次，就能挑一張對它有利的鄰居圖。  
  `test_advertise_rounds_only_move_forward`｜修正：1470ea1、eda21e4、45b9d12｜放回舊 bug：3 種，都抓到
- 份不夠或被換過時要發現（None 或和承諾的雜湊對不上），不能回傳看似正常的錯種子。  
  `test_shares_need_the_threshold_and_wrong_ones_are_noticed`｜修正：4b46bab｜放回舊 bug：2 種，都抓到
- 自我遮罩種子的份冒充臨時私鑰的份：伺服器兩種都拿到，就能解開遲到的更新。  
  `test_the_two_kinds_of_shares_are_not_interchangeable`｜修正：546d60e｜放回舊 bug：1 種，都抓到
- 惡意 VD 公告低階點（例如全零）公鑰：別台算共享金鑰時丟 ValueError，一台就讓所有誠實 VD 當掉。  
  `test_low_order_public_keys_are_refused_not_crashed_on`｜修正：546d60e｜放回舊 bug：1 種，都抓到
- 伺服器調包公鑰、給某台較小的 k、或謊稱它的鄰居都沒公告，讓它只剩一兩個成對遮罩。  
  `test_forged_or_inconsistent_key_lists_are_refused`｜修正：72c398d、9cd68bd｜放回舊 bug：3 種，都抓到
- 伺服器對不同 VD 說不同的斷線（或在場）名單，同時拿到某台的兩種種子。  
  `test_consistency_proof_binds_everything_it_claims`｜修正：527afb9、9cd68bd｜放回舊 bug：2 種，都抓到
- 分裂名單攻擊：跟一部分 VD 說「某台斷線」、跟其他的說「它在線」。至少一邊湊不滿證明，拿不到兩種份。  
  `test_split_view_of_the_dropout_list_reveals_nothing`｜修正：527afb9｜放回舊 bug：1 種，都抓到
- 鄰居圖不對稱時成對遮罩抵銷不掉；k=2 時斷一台就整輪失敗，不合法的 k 要直接拒絕。  
  `test_neighbor_graph_is_symmetric_and_regular`｜修正：72c398d｜放回舊 bug：2 種，都抓到
- 鄰居固定不變：攻擊者只要收買某台固定的 k 個鄰居。  
  `test_neighbor_graph_changes_every_round`｜修正：72c398d｜放回舊 bug：1 種，都抓到
- 在場鄰居不夠門檻的 VD 會拒絕遮罩，卻仍算在場：它的份湊不滿，整輪作廢。  
  `test_pruning_leaves_only_vds_that_can_be_recovered`｜修正：9cd68bd｜放回舊 bug：1 種，都抓到

## 資料、VD 端訓練、int8、統計與輸出（`tests/test_props_data.py`）

- 資料集刪掉幾天後，列號 ≠ 時間：視窗把 2/7 的車速和 2/15 的接在一起。  
  `test_windows_never_jump_over_missing_time`｜修正：a7bdf54｜放回舊 bug：1 種，都抓到
- 逐檔聚合：同一個 5 分鐘桶的分鐘分在兩個檔時，要和一次讀完的結果一樣。  
  `test_splitting_input_files_never_changes_the_aggregate`｜修正：9fc0555｜放回舊 bug：1 種，都抓到
- 長缺口、頭尾缺口一律保留缺值，不能補出不存在的資料；原有的值不動。  
  `test_only_short_inner_gaps_are_filled`｜修正：a7bdf54、9fc0555｜放回舊 bug：1 種，都抓到
- 某台 VD 訓練段全缺：測試視窗數對不上，整個全線評估當掉。  
  `test_vd_without_training_data_is_skipped_not_crashed_on`｜修正：9318c69｜放回舊 bug：1 種，都抓到
- 幾 KB 的 gzip 解壓成幾 GB：解壓後超過上限就不收，也不能先整個解開。  
  `test_decompression_stops_at_the_limit`｜修正：95987e2｜放回舊 bug：1 種，都抓到
- 伺服器出錯或被冒充時回一個無限長的回應，記憶體被吃光。  
  `test_download_size_is_capped`｜修正：2ef3f74｜放回舊 bug：1 種，都抓到
- 時間沒標時區時和 UTC 相減丟 TypeError，整筆量測被吞掉。  
  `test_latency_handles_times_with_or_without_zone`｜修正：2ef3f74｜放回舊 bug：1 種，都抓到
- 取樣率或步數和實際訓練不一致，算出來的 ε 就是錯的。  
  `test_sample_rate_and_steps_match_opacus`｜修正：a639e20、30af4c8｜放回舊 bug：2 種，都抓到
- ε 用 batch/n 或 1/步數近似會低估；每輪 accountant 歸零則漏算之前的輪次。  
  `test_reported_epsilon_uses_the_true_sampling_rate`｜修正：a639e20｜放回舊 bug：2 種，都抓到
- 省記憶體的寫法若和「逐筆裁剪再加總」不同，敏感度就不是 C，DP 保證不成立。  
  `test_gradient_sum_equals_individually_clipped_gradients`｜修正：30af4c8｜放回舊 bug：1 種，都抓到
- 一台 VD 訓練發散，NaN 汙染整個聯邦；只有發散時才送 diverged 欄位又讓 Flower 無法彙整。  
  `test_diverged_training_never_uploads_nonfinite_weights`｜修正：0da4caf、b7c8948｜放回舊 bug：2 種，都抓到
- 個人化微調發散時回報 NaN 誤差；應保留全域模型。  
  `test_diverged_finetuning_falls_back_to_the_global_model`｜修正：a92afdc｜放回舊 bug：1 種，都抓到
- 標頭謊報 4 TB 形狀讓 VD 記憶體爆掉；多塞的陣列要先雜湊完才發現簽章不對。  
  `test_vd_rejects_wrong_model_layout_before_reading_data`｜修正：4d724e8、00523f7、8674db2｜放回舊 bug：1 種，都抓到
- 比例接近 2 的次方時進位到 2^31，超出 int32，C 版默默變成負數。  
  `test_int8_multiplier_always_fits_int32`｜修正：3857025｜放回舊 bug：1 種，都抓到
- 權重或校正資料全 0（或極端值）時位移超出範圍：C 的未定義行為，或被型別默默截斷。  
  `test_c_export_is_safe_or_refused`｜修正：fa408e5、3857025｜放回舊 bug：1 種，都抓到
- 一次做三十幾個檢定只看未校正的 p，會有偽陽性；NaN 不算檢定數。  
  `test_holm_correction_only_makes_results_less_significant`｜修正：b6edcee｜放回舊 bug：2 種，都抓到
- 主表要用同 seed 配對的 t 檢定：方向、配對、信賴區間都要對。  
  `test_paired_difference_matches_by_seed_not_by_order`｜修正：b6edcee｜放回舊 bug：1 種，都抓到
- 一個 seed 發散（inf／nan）：標準差當掉，或整組平均變 inf。  
  `test_plotting_survives_diverged_or_empty_runs`｜修正：1cf1895、a639e20、0da4caf｜放回舊 bug：1 種，都抓到
- Windows 上目的檔被防毒短暫鎖住，整個實驗中斷；放棄時也不能弄壞原本的檔。  
  `test_csv_write_retries_and_never_leaves_a_half_file`｜修正：b2cef03｜放回舊 bug：1 種，都抓到
- 中位數、Krum 的敏感度不是 C/n：雜訊不夠，卻仍宣稱 client-level ε。  
  `test_client_level_epsilon_is_claimed_only_for_plain_averaging`｜修正：b49199e｜放回舊 bug：1 種，都抓到
- 重送、亂序、竄改、掉包任意混合：每則訊息最多交付一次、內容正確，之後的訊息不受影響。  
  `test_records_are_delivered_at_most_once_and_intact`｜修正：e546f2f｜放回舊 bug：2 種，都抓到
- f-string 巢狀同引號只有 3.12 以上能跑；桌機是 3.11，一執行就語法錯誤。  
  `test_every_script_parses_on_python_311`｜修正：a896335｜放回舊 bug：1 種，都抓到
- py-modules 漏列模組：原始碼資料夾跑得動，安裝後 import 就失敗。沿著 import 關係一路檢查。  
  `test_every_import_of_a_packaged_module_is_packaged_too`｜修正：5601838｜放回舊 bug：1 種，都抓到

## 即時預測與網頁（`tests/test_props_forecast.py`）

- 回測時多抓的「未來」資料參與補值，回測誤差看起來比實際好。  
  `test_predictions_never_depend_on_future_data`｜修正：c0c2bdf｜放回舊 bug：2 種，都抓到
- 過期資料仍照樣預測；欄位標的時刻和真正的目標時段對不上。  
  `test_stale_data_gives_no_prediction_and_labels_match_the_clock`｜修正：c0c2bdf、609ff01、32cf358｜放回舊 bug：1 種，都抓到
- 別台都正常、只有這台停止回報：舊資料被當成最新的往後預測。  
  `test_one_silent_vd_never_shows_old_data_as_current`｜修正：c0c2bdf、609ff01｜放回舊 bug：2 種，都抓到
- TDX 跳分鐘，最後一桶湊不到 3 分鐘：32 台全部顯示「資料不足」。  
  `test_cloud_uses_last_complete_bucket_when_minutes_are_skipped`｜修正：609ff01、32cf358｜放回舊 bug：2 種，都抓到
- 只抓固定 70 分鐘：lookback 大於 12 的模型永遠顯示資料不足。  
  `test_enough_minutes_are_fetched_for_any_lookback`｜修正：99a389d｜放回舊 bug：1 種，都抓到
- 30 分鐘模型被當成 5 分鐘模型遞迴，標示的時間全錯。  
  `test_only_single_step_models_are_accepted`｜修正：be0b55c｜放回舊 bug：2 種，都抓到
- 資料有斷層時，即時預測的 80% 切點和訓練不同，標準化參數就不一樣。  
  `test_live_normalisation_equals_training_normalisation`｜修正：be0b55c｜放回舊 bug：1 種，都抓到
- 公開網址被一個人狂刷：只限制那個人，過了時間窗要放行。  
  `test_rate_limit_is_per_client_and_recovers`｜修正：c0c2bdf｜放回舊 bug：2 種，都抓到
- 單一來源佔滿所有連線；或連線結束沒還位置，久了誰都連不進來。  
  `test_connection_slots_balance_for_every_client`｜修正：8542f3d｜放回舊 bug：2 種，都抓到
- 開執行緒失敗、總數已滿時也要把位置還回去。  
  `test_connection_slots_are_returned_on_every_path`｜修正：99a389d、8542f3d｜放回舊 bug：2 種，都抓到
- 每分鐘重新登入（一天約 3000 次）讓金鑰被停用：只有快取沒了或被作廢時才換，而且一次呼叫最多換一次。  
  `test_tdx_token_is_reused_and_refreshed_at_most_once`｜修正：79da484｜放回舊 bug：2 種，都抓到
- TDX 回應只檢查壓縮前的大小，解壓後可以大一千倍。  
  `test_tdx_response_size_is_capped_after_decompression`｜修正：95987e2｜放回舊 bug：1 種，都抓到
- 網址設錯或被改掉時，token 會送到別人的主機；標頭格式錯誤的訊息也會把 token 印進紀錄。  
  `test_cloud_run_token_only_goes_to_cloud_run_and_never_to_logs`｜修正：27f504d｜放回舊 bug：2 種，都抓到
- 欄頭出現「0 分前／0 分後」：四捨五入把不到半分鐘的差距變成 0。每一秒都檢查（前後 25 分鐘）。  
  `test_relative_time_label_never_says_zero_minutes`｜修正：9f02416、fc8a3c5｜放回舊 bug：2 種，都抓到

## 沒有寫成屬性測試的

- 91f039c（PowerShell `-Seeds` 解析）、7527fe2（Windows PyTorch DLL）、72f98fc（`analyze.py` 的 Windows 路徑）：只在 Windows 出現，這次在 Linux 環境驗證不了。
- a896335（f-string 引號）、5601838（漏列模組）：改成逐檔檢查所有程式，不是隨機輸入。
- `taiwan-cloud-run/main.py`、`freeway.py`：需要 flask／Google 套件，沒有測；它用的 `data.py`、`vd_preprocess.py`、`vd_parse.py` 和根目錄相同，有測到。
- 文件用詞、統計結論寫錯的修正：不是程式行為。
