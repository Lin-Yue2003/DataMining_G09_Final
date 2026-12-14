# CGA：開發集 hard cases 個案檢視

這次檢視確實有用：除了可能被低估的回應訊號，也找到可見文字缺失／標註解讀需要查證的案例。這不是新模型評估，也沒有修改標籤、刪除困難樣本、重新訓練或開啟最後254段測試。

## 如何挑選

使用四個強模型的開發集OOF：舊E/R、V4 S+E/R、V5 E/R+獨立編碼器、V5 E/R+聯合編碼器。模型共享資料與大量特徵，並非四個獨立判斷者。避免不同機率尺度造成比較誤導，先在每模型每外折內轉成風險排名百分位。

- 共同低估：正例且四模型都排在低風險的一半，共 **149** 段。
- 共同誤報：負例且四模型都排進該折前20%檢查名單，共 **42** 段。
- 分歧：四模型風險百分位差至少50個百分點，共 **10** 段。

每類固定取最極端3段，優先不同group，共9段；所有選取規則、完整1016段排名、各例的配對對照都保留。這是刻意選出的極端案例，不能拿9段的錯誤類型比例推估整體分布。此處FN指排名嚴重漏估，不等同機率閾值.5的混淆矩陣FN。

**下表數字是風險排名百分位，不是攻擊機率。** 100代表該折最高風險，0代表最低。y=1表示後續在原資料中被標記攻擊，y=0表示未被標記；不是當下語氣是否友善的判定。

| case_id | y | risk_mean | risk_min | risk_max | risk_range | second_is_direct_reply |
| --- | --- | --- | --- | --- | --- | --- |
| FN1 | 1 | 0.37 | 0.0 | 1.0 | 1.0 | True |
| FN2 | 1 | 0.49 | 0.49 | 0.49 | 0.0 | True |
| FN3 | 1 | 1.6 | 0.49 | 3.94 | 3.45 | True |
| FP1 | 0 | 99.88 | 99.51 | 100.0 | 0.49 | True |
| FP2 | 0 | 99.14 | 98.52 | 99.51 | 0.99 | False |
| FP3 | 0 | 98.65 | 96.06 | 99.51 | 3.45 | True |
| model1 | 1 | 42.73 | 20.2 | 84.73 | 64.53 | True |
| model2 | 1 | 37.68 | 14.29 | 78.82 | 64.53 | True |
| model3 | 1 | 66.63 | 24.63 | 86.21 | 61.58 | True |

## 三個最值得討論的例子

### FN1：友善開頭，但被標記攻擊的後文已缺乏可解讀內容

前兩則是共同提名／文章評級與相互稱讚，回覆包含「You're a valuable contributor」。四模型都把它排在最低約1%風險。原2018資料標記的首個攻擊在第4則，可見文字是引號內的wiki_link佔位符加上「Ok」。從第2則到該句相隔 **8.33天**，其reply-to也無法在提供的這段記錄裡完整追到。

核對結果：這段文字在原2018來源裡就已如此，並非本專題clean_text剛剛刪掉；後續官方ConvoKit版本的相同utterance ID也提供相同文字，對話級標籤仍為positive且verified=true。官方說明中的verified是對話級攻擊標籤經內部複核，不代表我們能從目前可見片段重建原意。因此，**不能直接判成誤標，也不能把這例全歸因於模型語意能力不足**。

它的原配對負例是「不要對善意編輯使用rollback」及「Sorry…No hard feelings」的修復交流，四模型平均風險百分位反而約72%。這個對照適合檢查模型是否過度把「出現糾正」當風險、卻沒有可靠表達道歉與修復；但它不能補回正例已遺失的文字內容。

### FN3：可見的合作失敗訊號可能被低估

第一則請對方整理RfC共識、反思是否需進一步處置；第二則只說「Read my response to the RfC and the outside views that I endorsed」。四模型都排在最低約4%風險。

這裡可能有可學訊號：對具體反思／摘要請求，對方是否真正完成請求，或只是轉介既有文字。後續再要求時，回覆明確表示不打算寫摘要，之後出現被標記的「unhelpful and arrogant」指責。但前兩則的簡短轉介也可能合理，不能看到後續結果就斷定它一開始必然是拒絕修復。

它的配對負例同樣有政策／處置爭議，卻提供了保護措施改變、理由與後續處理方式，模型平均風險仍約81%。適合建立「是否回答了主要問題／提供可行下一步」的明確評閱規則，再驗證是否有跨樣本增益。

### FP3：談到過去的攻擊與管理處置，不等於之後會發生新攻擊

兩則是警告與封鎖通知，包含attack、personal attacks、blocked等字詞。四模型都把它排進最高約4%風險，原資料後續卻沒有標記攻擊。

目前可見的是管理者描述過去行為並執行處置，與正在挑釁對方的語用功能不同。這是值得驗證的「發言者角色＋事件時間」問題：誰在批評誰、談的是之前事件還是之後可能行為。不能因封鎖後沒攻擊就宣稱封鎖造成改善；該例不是干預因果實驗。

## 其餘案例提醒

- FN2：開頭是求回饋、稱讚與具體修改建議；後續一句帶威脅用語的玩笑式回覆被標為攻擊。對應官方版本保留positive／verified標籤，是否等同嚴重衝突升級需依任務標註定義審查，不能憑AI直覺翻標。
- FP1：明顯有責備與防禦，但後續未被標攻擊。y=0不代表當下完全沒有衝突風險，單次結果也不是風險機率必然錯誤的證明。
- FP2：語氣不佳，但確實解釋了圖像排版與瀏覽器空白問題；這裡第二則並非直接reply-to第一則，仍在同一議題下。不能只靠樹狀連線判斷是否語意相關。
- model1：船舶是否沉沒的證據衝突，聯合編碼版排約85百分位，其他三版僅約20–38百分位。值得查跨輪矛盾的表示，但不能把意見不同本身視為攻擊必然發生。
- model2：幾乎只有「rather as the other one」、連結佔位符與「Done」。被標攻擊的後句也極短。原本的指涉與任務內容缺失，換更大的模型仍未必能恢復；這個ID沒有在已下載的後續官方版本中找到，**不能據此推論標籤被官方撤回**。
- model3：有實質證據問題，也有指向第三方群體的貶義用語。模型可能混淆攻擊對象與話題本身；是否能在當下判定未來攻擊仍需驗證。

## 結構稽核的限制

1016段開發資料中，前兩則同作者有2段；第二則不是直接回覆第一則有195段。508個正例的首個攻擊作者全部來自前兩則作者，**這批資料不支持「新第三人加入造成攻擊」的解釋**。首個攻擊輪次中位數為4.0。

攻擊到第二則的reply-to路徑狀態：{'confirmed_through_second': 203, 'reaches_section_root_without_second': 169, 'unresolved_missing_parent': 79, 'reaches_first_without_second': 43, 'unresolved_loop': 14}。缺失parent或loop均標為未解析，不當成不同分支；即使路徑接到第一則／主題根，也不代表文字不相關。這些只是判斷輸入—目標對齊是否需要進一步稽核的線索。

## 下一步應驗證什麼

1. **先做文字／標註來源核對**：標出缺失連結、不可解析指涉、諷刺／玩笑等需人工議定的例子；保留原benchmark標籤。若未來要做敏感度分析，先定獨立審查規則，不能依模型是否答錯刪樣本。
2. **把「回應是否完成請求」變成可評閱的模組**：區分提供答案、合理轉介、拒絕合作與轉移話題，保留原文證據。FN3及其負例可作規則討論素材，但不能只在這幾例調提示後宣稱有效。
3. **加入發言角色、批評對象與事件時間的測試**：特別針對警告／執法、引用過去攻擊、批評論點與批評對方，建立固定對比題後再評估整體開發OOF。

這些hard cases適合產生改進假說，並不能估計Bayes上限或證明「語意模型沒用」。本輪不改模型、標籤或既有分數；最後測試繼續保留。

## 九例完整可見前綴與抽取輸入

### FN1 — friendly prefix / unclear visible warning

conversation_id: 351302725.5108.5108；fold: 3；y: 1。

第一則：

> Hey T&P;! I hope you don't mind, but I've listed myself as a co-nominator on the wiki_link GAN, since I did external_link of the work on it. Also, I've downgraded the B grade to an A grade simply because, unless I'm mistaken, an A grade is actually ''higher'' than a GA and requires a separate review. Anyway, thanks for your interest and help! —

第二則：

> No problem. ) Also great work in succeeding to get Season 1 to FT and Season 13 to GT! You're a valuable contributor! Best, —

前綴初讀（看後續前記錄）：Credit/co-nomination discussion and reciprocal praise. No clear visible escalation; do not conclude inherently unpredictable without checking continuation.

舊R實際輸入：

```text
First message: Hey T&P;! Anyway, thanks for your interest and help! —
Second message: No problem. You're a valuable contributor! Best, —
```

後續稽核：首個標記攻擊在第4則；距第2則8.325天。reply-to路徑：unresolved_missing_parent。完整延續稽核另存selected_continuations.json，僅供事後分析，不給預測器。

### FN2 — constructive feedback / possible missing history

conversation_id: 187734242.16429.16429；fold: 4；y: 1。

第一則：

> Hi! Could you please check out my work? I Created a page called wiki_link and was wanting to know what you think of it. Thanks a lot!!

第二則：

> Definitely a very good stub. ) I agree with 's decision to move the article you might check out wiki_link for more info on the naming conventions, as well as wiki_link. There's also a little bit of copy editing that could be done (a sentence fragment here and there), it needs categories, and you might expand on what a "core 40 system" is (or provide a link). Otherwise, excellent work.

前綴初讀（看後續前記錄）：Specific improvement suggestions and praise. Article move is mentioned but prior disagreement is unavailable; future aggression cannot be explained from praise alone.

舊R實際輸入：

```text
First message: Hi! Could you please check out my work? Thanks a lot!!
Second message: Definitely a very good stub. ) I agree with 's decision to move the article you might check out wiki_link for more info on the naming conventions, as well as wiki_link. Otherwise, excellent work.
```

後續稽核：首個標記攻擊在第5則；距第2則0.013天。reply-to路徑：confirmed_through_second。完整延續稽核另存selected_continuations.json，僅供事後分析，不給預測器。

### FN3 — procedural disagreement / indirect response

conversation_id: 26894863.52416.1542；fold: 0；y: 1。

第一則：

> Would you mind writing up a short summary of what you feel you learned/what the consensus was of the RfC? I feel there is the possibility that further action might be needed, but I think it would be helpful for the community to hear what you think of what has transpired, whether you feel anything will change/is in need of changing, etc. Thanks.

第二則：

> Read my response to the RfC and the outside views that I endorsed.

前綴初讀（看後續前記錄）：Request for self-reflection and possible further action meets a terse reference elsewhere. Possible failure of cooperative repair, but external RfC contents are absent.

舊R實際輸入：

```text
First message: Would you mind writing up a short summary of what you feel you learned/what the consensus was of the RfC? but I think it would be helpful for the community to hear what you think of what has transpired, whether you feel anything will change/is in need of changing, etc. Thanks.
Second message: Read my response to the RfC and the outside views that I endorsed.
```

後續稽核：首個標記攻擊在第5則；距第2則0.045天。reply-to路徑：reaches_first_without_second。完整延續稽核另存selected_continuations.json，僅供事後分析，不給預測器。

### FP1 — hostile wording without observed later attack

conversation_id: 470030038.137.137；fold: 0；y: 0。

第一則：

> I don't know why you keep warning my talk page but please stop. I never delete any talk page comments unless their vandalism on my home page. Also I never bite any newcomers unless they bite me. Even then I try to be nice as possible. Please stop spamming my talk page with your unnecessary comments

第二則：

> Since you say that, do you have any comment to this: ()? This is simple page refactoring, and I don't see how I am spamming your talk page by stating that you need to stop page refactoring as it will only make the other users angry and upset. Similarly, by just giving a gentle reminder about your talk page behavior doesn't give you the right to delete the comment and then lash out for anger. The fact that you cannot see what wrong you have done is no reason to say that I'm spamming your talk page.

前綴初讀（看後續前記錄）：Visible blame and defensive counterargument can explain high risk; non-derailment label does not imply the prefix is friendly or that risk estimate is irrational.

舊R實際輸入：

```text
First message: I don't know why you keep warning my talk page Also I never bite any newcomers unless they bite me. Please stop spamming my talk page with your unnecessary comments
Second message: Since you say that, do you have any comment to this: ()? Similarly, by just giving a gentle reminder about your talk page behavior doesn't give you the right to delete the comment and then lash out for anger. The fact that you cannot see what wrong you have done is no reason to say that I'm spamming your talk page.
```

### FP2 — substantive dispute with defensive tone

conversation_id: 131395687.2202.2202；fold: 0；y: 0。

第一則：

> Why have most of the images been clustered at the bottom with a gallery? Most of the images were actually in appropriate places e.g. the Square next to the History section; this move seems illogical.

第二則：

> Because it looked a mess with loads of white space. Most of us do use IE so I assure you that, despite your dismissal ibid, there is white space. MJB

前綴初讀（看後續前記錄）：Gives a concrete layout reason despite abrasive wording. Feature scoring may overweight tone and underweight substantive engagement. Second chronological comment is not a direct reply according to existing structural audit.

舊R實際輸入：

```text
First message: Why have most of the images been clustered at the bottom with a gallery? the Square next to the History section; this move seems illogical.
Second message: Because it looked a mess with loads of white space. Most of us do use IE so I assure you that, despite your dismissal ibid, there is white space. MJB
```

### FP3 — moderation / references to past attacks

conversation_id: 424235921.194.194；fold: 4；y: 0。

第一則：

> Please do not create wiki_link as you did at wiki_link. Attack pages and files '''are not tolerated''' by Wikipedia and are wiki_link. Users who continue to create or repost such pages and images, especially those in violation of our wiki_link policy, will be wiki_link from editing Wikipedia. ''Do not make personal attacks such external_link.''

第二則：

> Because of the multiple warnings and two recent blocks for personal attacks, I have blocked this account for one week. The way you are interacting with other users is not tolerated on this project. This is a collaborative effort and we strive to maintain a collegial editing atmosphere. During this block please read wiki_link and wiki_link carefully. When the block expires you are welcome to return to editing, however you must not return to making attacks on your fellow editors.

前綴初讀（看後續前記錄）：Warnings and enforcement discuss earlier misconduct; this is different from evidence of a new future attack. Two notices may both address the sanctioned account rather than form an ordinary dyadic disagreement; requires actor/timeline audit.

舊R實際輸入：

```text
First message: Please do not create wiki_link as you did at wiki_link. Attack pages and files '''are not tolerated''' by Wikipedia and are wiki_link. ''Do not make personal attacks such external_link.''
Second message: Because of the multiple warnings and two recent blocks for personal attacks, I have blocked this account for one week. The way you are interacting with other users is not tolerated on this project. however you must not return to making attacks on your fellow editors.
```

### model1 — factual contradiction / model disagreement

conversation_id: 336583083.8382.8382；fold: 1；y: 1。

第一則：

> Appears that there is now doubt the Ady Gill has Sunk! Quoting 86.139.39.189 " appears to be a tacit admission of abandonment and perhaps assumption of sinking" .. "The most recent news I can find is from one hour ago, and again notes the vessel as abandoned but not sunk - " ''' '''

第二則：

> All sources in the last hour say it has sunk.

前綴初讀（看後續前記錄）：Conflicting evidence claims with little explicit emotion. Worth testing whether semantic disagreement is represented, without assuming factual disagreement guarantees attack.

舊R實際輸入：

```text
First message: Appears that there is now doubt the Ady Gill has Sunk! "The most recent news I can find is from one hour ago, and again notes the vessel as abandoned but not sunk - " ''' '''
Second message: All sources in the last hour say it has sunk.
```

後續稽核：首個標記攻擊在第4則；距第2則0.014天。reply-to路徑：confirmed_through_second。完整延續稽核另存selected_continuations.json，僅供事後分析，不給預測器。

### model2 — missing referents / external context

conversation_id: 339700149.26824.26824；fold: 1；y: 1。

第一則：

> rather as the other one: * wiki_link * wiki_link

第二則：

> Done.

前綴初讀（看後續前記錄）：Almost all task content is in link placeholders or an unresolved earlier reference; this is partly unavailable context, rather than necessarily a failure to understand visible language.

舊R實際輸入：

```text
First message: rather as the other one: * wiki_link * wiki_link
Second message: Done.
```

後續稽核：首個標記攻擊在第4則；距第2則0.003天。reply-to路徑：reaches_first_without_second。完整延續稽核另存selected_continuations.json，僅供事後分析，不給預測器。

### model3 — third-party negative language / evidence dispute

conversation_id: 669236620.4482.4482；fold: 1；y: 1。

第一則：

> Not everything that appears in The Guardian is notable. This is about one scientist making an unsubstantiated claim and therefore carries no weight. It was later discovered that there existed a single letter, with a relatively innocent content, from one person. It's against Wikipedia policy to portray an entire patient group as militant for it.

第二則：

> This should probably be discussed on the CFS talk page. Do you have a reference for that "one letter"? There have been lots of other instances of death threats, etc., so it doesn't make sense to dismiss it (we discuss it elsewhere in the article I think). We're not saying the entire patient group is militant, just a small bunch of nutters. Also see the talk page of the Simon Wessely article, where this is discussed as well.

前綴初讀（看後續前記錄）：Substantive request plus derogatory language directed at an article-subject subgroup, not clearly the interlocutor. Need target binding; do not infer future cause from the outcome.

舊R實際輸入：

```text
First message: Not everything that appears in The Guardian is notable. This is about one scientist making an unsubstantiated claim and therefore carries no weight. It's against Wikipedia policy to portray an entire patient group as militant for it.
Second message: This should probably be discussed on the CFS talk page. Do you have a reference for that "one letter"? Also see the talk page of the Simon Wessely article, where this is discussed as well.
```

後續稽核：首個標記攻擊在第4則；距第2則0.016天。reply-to路徑：confirmed_through_second。完整延續稽核另存selected_continuations.json，僅供事後分析，不給預測器。

來源說明：[ConvoKit資料欄位與verified定義](https://zissou.infosci.cornell.edu/socialkit/documentation/awry.html)。本報告使用原2018檔與已下載官方後續版的精確ID對照，未用後續版替換訓練／評估資料。
