#!/usr/bin/env python3
"""依 lora.md 手冊產生 Qwen3.5 9B LoRA 的平衡 SFT 語料。"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("STANCE_REPO", str(HERE.parent)))
OUT = Path(os.environ.get("LORA_DATA_OUT", str(HERE / "data")))
SEED = 42

SYSTEM_PROMPT = (
    "你是台灣政治語意分析模型。請嚴格區分「客觀事實」與「主觀立場」，"
    "先判斷句子是否僅為純新聞陳述，再分析對象與語氣（含反諷、反串），"
    "最後輸出藍綠傾向百分比（中立請給 50/50）。禁止對純事實做過度政治聯想，"
    "一律使用台灣繁體中文 JSON 回覆。"
)


def read_json(rel: str):
    return json.loads((REPO / "data" / rel).read_text(encoding="utf-8"))


def unique(items: list[str]) -> list[str]:
    seen, out = set(), []
    for item in items:
        item = item.strip()
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def raw(
    text: str,
    label: str,
    category: str,
    subtype: str,
    tone: str,
    target: str,
    factual: bool,
    reason: str,
) -> dict:
    return {
        "text": text,
        "label": label,
        "category": category,
        "subtype": subtype,
        "tone": tone,
        "target": target,
        "factual": factual,
        "reason": reason,
    }


def split_bucket(records: list[dict], n_dev: int, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    shuffled = records[:]
    rng.shuffle(shuffled)
    return shuffled[n_dev:], shuffled[:n_dev]


def combine_texts(prefixes: list[str], tails: list[str], count: int, seed: int) -> list[str]:
    pool = unique([p + t for p in prefixes for t in tails])
    if len(pool) < count:
        raise RuntimeError(f"組合句不足：需要 {count}，只有 {len(pool)}")
    random.Random(seed).shuffle(pool)
    return pool[:count]


def build_direct() -> list[dict]:
    out: list[dict] = []
    # 1) 挺沈（綠）
    prefixes = [
        "這次台北市長我投沈伯洋，", "我支持沈伯洋，", "唯一支持沈伯洋，",
        "推沈伯洋，", "我的票會投給沈伯洋，", "這次一定投沈伯洋，",
        "台北需要沈伯洋，", "我挺沈伯洋，", "市長票我給沈伯洋，",
        "拜託大家支持沈伯洋，", "我真心覺得沈伯洋比較適合，", "選市長我選沈伯洋，",
        "我站沈伯洋這邊，", "全家這次都會投沈伯洋，",
    ]
    tails = [
        "抗中保台的立場要有人守住。", "他講話有邏輯，市政藍圖也交代得清楚。",
        "至少他敢把認知作戰跟中國滲透講清楚。", "學者出身，對都更跟防災的規劃很務實。",
        "比只會剪綵的公子哥好太多了。", "掃街超親民，跟民眾互動沒有官架子。",
        "民防跟國安觀念很重要，首都市長懂這個是加分。", "他願意碰松山機場遷建這種難題。",
        "政見發表會上表現穩，回答問題不閃躲。", "台北需要新的氣象，讓專業的人來做。",
        "他靠自己的專業一路走上來，不是靠家族背景。", "造勢場上年輕人很多，氣勢真的起來了。",
        "他對捷運跟社宅的規劃比對手清楚。", "看過他的質詢，準備很充分，不是空降來混的。",
        "這次提的人選總算有在談政策。", "他對內湖交通提出具體時程，不是只喊口號。",
        "市長需要會做事的人，沈伯洋做得到。", "我欣賞他敢講真話，不像別人只會打太極。",
        "這次投票我只看政見，沈伯洋的最完整。", "抗中保台加市政專業，這就是我要的人選。",
    ]
    texts = combine_texts(prefixes, tails, 105, 101)
    out += [raw(t, "綠", "direct", "挺沈", "直白支持", "沈伯洋", False, "文句直接表態支持沈伯洋，因此偏向綠方。") for t in texts]

    # 2) 罵沈（藍）
    insults = [
        "真的有夠無能", "爛死了", "只會講幹話", "有夠草包", "根本不懂市政",
        "整天只會扯認知作戰", "雙標到不行", "問東答西", "只會背名詞", "超級自以為是",
        "令人失望透頂", "有夠廢", "只會演", "空話一堆", "沒料又愛蹭",
        "讓人看不下去", "根本來亂的", "越看越生氣", "完全不行", "笑話一則",
    ]
    tails = [
        "還想選台北市長，笑死人。", "這種人要當市長真的可怕。", "被問到市政就只會跳針。",
        "空降台北沒多久，根本不懂地方需求。", "整天只會喊口號，沒有半點市政內容。",
        "出來選就是給大家看笑話。", "一副高高在上的樣子，看了就討厭。",
        "連議員質詢都答不好，還想管市政府。", "只會蹭聲量，對台北沒有貢獻。",
        "講得一口好政策，實際上都做不到。", "學歷漂亮不等於會做事。", "這次真的看不下去。",
        "叫他先去當議員練練再來。", "台北市民沒有欠他。", "這種水準真的不要出來選。",
    ]
    templates = [
        lambda a, b: f"沈伯洋{a}，{b}", lambda a, b: f"我真的覺得沈伯洋{a}，{b}",
        lambda a, b: f"看到沈伯洋就覺得{a}，{b}", lambda a, b: f"沈伯洋這次真的{a}，{b}",
        lambda a, b: f"別鬧了，沈伯洋{a}，{b}",
    ]
    pool = unique([tpl(a, b) for a in insults for b in tails for tpl in templates])
    random.Random(102).shuffle(pool)
    texts = pool[:105]
    out += [raw(t, "藍", "direct", "罵沈", "直白批評", "沈伯洋", False, "文句直接批評沈伯洋，因此偏向藍方。") for t in texts]

    # 3) 挺蔣（藍）
    prefixes = [
        "這次台北市長我支持蔣萬安，", "我挺蔣萬安，", "市長票我會投蔣萬安，",
        "唯一支持蔣萬安連任，", "台北市還是交給蔣萬安最安心，", "我支持蔣萬安再做四年，",
        "這次我站蔣萬安這邊，", "全家都會投蔣萬安，", "推蔣萬安，",
        "我覺得蔣萬安最適合當市長，", "請大家支持蔣萬安，", "這一票我投給蔣萬安，",
        "蔣萬安值得連任，", "我對蔣萬安的施政很有感，",
    ]
    tails = [
        "都更八箭真的讓很多老屋住戶看到希望。", "捷運工程進度看得到，不是只會喊口號。",
        "育兒津貼跟好孕專車幫了我們家很多。", "大巨蛋拖了這麼多年，他真的處理掉了。",
        "市政穩定，市場掃街也很親民。", "議會答詢越來越穩，面對質疑都能講清楚。",
        "李四川團隊執行力強，工程有在推。", "雙城論壇維持兩岸交流，對經貿有幫助。",
        "颱風天坐鎮災害應變中心，至少人在狀況內。", "生生喝鮮奶跟營養午餐升級，家長很有感。",
        "台北這幾年的治安跟市容維持得不錯。", "他不會整天搞意識形態，有在做事。",
        "捷運東環段跟都更都有在推進。", "公托和社宅政策對年輕人比較友善。",
        "市政有節奏，不會一天到晚跟中央對罵。", "我住台北這麼久，這幾年生活還算穩定。",
        "他對里民需求反應滿快的。", "交通跟環保政策都有延續，不會翻來覆去。",
        "比起對手，他至少懂市政府怎麼運作。", "台北需要穩穩做事的人，蔣萬安做得到。",
    ]
    texts = combine_texts(prefixes, tails, 105, 103)
    out += [raw(t, "藍", "direct", "挺蔣", "直白支持", "蔣萬安", False, "文句直接表態支持蔣萬安，因此偏向藍方。") for t in texts]

    # 4) 罵蔣（綠）
    insults = [
        "爛透了", "真的有夠無能", "只會剪綵", "遇到爭議就甩鍋中央", "有夠愛做秀",
        "市政空轉", "公子哥樣", "只會講漂亮話", "不沾鍋", "沒什麼代表作",
        "反應慢半拍", "政策跳票", "沒有魄力", "越看越失望", "只會靠幕僚",
        "空話一堆", "連大巨蛋都管不好", "內湖塞車放著爛", "講得比做得多",
        "傲慢自大", "只會壓新聞", "一事無成", "讓人看不下去",
    ]
    tails = [
        "大巨蛋漏水修了這麼久還在漏。", "內湖塞車四年完全沒解。", "都更進度慢到讓人搖頭。",
        "颱風天不在災害應變中心。", "市民問政見只會跳針。", "封殺媒體提問，不敢面對監督。",
        "雙城論壇只會行禮如儀。", "重大工程延宕都推給前朝。", "市場掃街也只會擺拍。",
        "捷運工程延誤沒有交代。", "預算一直加碼，問題還是沒解決。", "只會蹭大型活動。",
        "對議員質詢答非所問。", "會做事三個字跟他無關。", "台北市不能再這樣空轉四年。",
    ]
    templates = [
        lambda a, b: f"蔣萬安{a}，{b}", lambda a, b: f"我真的覺得蔣萬安{a}，{b}",
        lambda a, b: f"看到蔣萬安就覺得{a}，{b}", lambda a, b: f"蔣萬安這次真的{a}，{b}",
        lambda a, b: f"別鬧了，蔣萬安{a}，{b}",
    ]
    pool = unique([tpl(a, b) for a in insults for b in tails for tpl in templates])
    random.Random(104).shuffle(pool)
    texts = pool[:104] + ["蔣萬暗吃大便，這種市政水準真的笑死人。"]
    out += [raw(t, "綠", "direct", "罵蔣", "直白批評", "蔣萬安", False, "文句直接批評蔣萬安，因此偏向綠方。") for t in texts]
    assert len(out) == 420
    return out


def build_sarcasm() -> list[dict]:
    sarc = [x for x in read_json("train/sarc600.json") if x.get("sarcasm")]
    by_label: dict[str, list[str]] = {"綠": [], "藍": []}
    meta: dict[str, list[dict]] = {"綠": [], "藍": []}
    for row in sarc:
        label = "綠" if row["stance"] == "green" else "藍"
        target = "蔣萬安" if label == "綠" else "沈伯洋"
        technique = row.get("technique", "反諷")
        tone = "反串成支持者" if technique == "反串成對方支持者" else "反諷批評"
        by_label[label].append(row["t"])
        meta[label].append(
            raw(
                row["t"], label, "sarcasm", "反諷／反串", tone, target, False,
                f"表面以「{technique}」方式稱讚，實際是在諷刺{target}，因此偏向{label}方。",
            )
        )
    # 補足到每邊 230 句（最後各抽 210）；綠酸蔣、藍酸沈
    greens = [
        "蔣市長好棒棒，{issue}也能說成政績。",
        "感謝蔣市長德政，{issue}都變成台北特色了。",
        "蔣萬安真的超會做事，{issue}四年來始終如一。",
        "蔣市長真是市民之福，{issue}都能處理得這麼有創意。",
    ]
    greens_issues = [
        "大巨蛋漏水", "內湖塞車", "都更卡關", "捷運延誤", "颱風天不在應變中心",
        "市場掃街擺拍", "只會剪綵", "公車脫班", "路平破功", "社宅跳票",
        "大巨蛋座椅漏水", "交通打結", "工程延宕", "政見跳票", "媒體封殺",
        "預算膨脹", "都更龜速", "行人地獄", "公托不足", "施政空轉",
    ]
    for issue in greens_issues:
        for tpl in greens:
            by_label["綠"].append(tpl.format(issue=issue))
            meta["綠"].append(
                raw(tpl.format(issue=issue), "綠", "sarcasm", "反諷／反串", "反諷批評", "蔣萬安", False,
                    f"表面稱讚蔣萬安，實際拿「{issue}」酸他，因此偏向綠方。")
            )
    blues = [
        "沈伯洋真的太神了，{issue}都能講得跟真的一樣。",
        "謝謝沈大委員示範，{issue}也算是市政專業。",
        "沈伯洋真的超強，{issue}不到幾個月就學會了呢。",
        "沈大委員真是台北的救星，{issue}也可以說成負責。",
    ]
    blues_issues = [
        "空降台北", "市政名詞背很快", "問政跳針", "只會扯認知作戰", "論文爭議",
        "抹黑戰術", "造勢場人多", "掃街直播", "抗中保台口號", "民防課本內容",
        "立法院質詢", "政策抄襲", "人設包裝", "網路聲量", "媒體專訪",
        "國安論述", "法案提案", "地方服務", "選民陳情", "市政願景",
    ]
    for issue in blues_issues:
        for tpl in blues:
            by_label["藍"].append(tpl.format(issue=issue))
            meta["藍"].append(
                raw(tpl.format(issue=issue), "藍", "sarcasm", "反諷／反串", "反諷批評", "沈伯洋", False,
                    f"表面稱讚沈伯洋，實際拿「{issue}」酸他，因此偏向藍方。")
            )
    out: list[dict] = []
    for label in ("綠", "藍"):
        dedup: dict[str, dict] = {}
        for item in meta[label]:
            dedup.setdefault(item["text"], item)
        items = list(dedup.values())
        if len(items) < 210:
            raise RuntimeError(f"{label} 反諷句不足 210：{len(items)}")
        random.Random(201 + (0 if label == "綠" else 1)).shuffle(items)
        out.extend(items[:210])
    return out


def build_neutral() -> list[dict]:
    news_bases = [
        ("沈伯洋辦公室公布週末掃街路線，車隊將從松山區出發。", "沈伯洋"),
        ("蔣萬安辦公室公布市場拜訪行程，將走訪士林與北投。", "蔣萬安"),
        ("台北市選舉委員會公告市長候選人號次抽籤結果。", "無"),
        ("台北市政府發布新聞稿說明大巨蛋漏水修繕工程進度。", "無"),
        ("中央選舉委員會公布直轄市長選舉登記候選人名單。", "無"),
        ("台北市警察局提醒投票日應攜帶身分證、印章與投票通知單。", "無"),
        ("台北市選舉委員會說明投票所設置地點與開放查詢時間。", "無"),
        ("蔣萬安出席市議會施政報告，說明捷運環狀線工程進度。", "蔣萬安"),
        ("沈伯洋舉行交通政策記者會，公布自行車路網規劃。", "沈伯洋"),
        ("台北市政府公告市區道路施工路段與交通管制範圍。", "無"),
        ("中央氣象署預報台北市區有短暫陣雨，氣溫約二十至二十五度。", "無"),
        ("台北捷運公司公告板南線例行軌道檢修時段。", "無"),
        ("市府新聞稿指出台北市立圖書館週末活動時程。", "無"),
        ("台北市選舉委員會公布公辦政見發表會場次與轉播頻道。", "無"),
        ("蔣萬安辦公室表示將與交通局討論內湖交通改善方案。", "蔣萬安"),
        ("沈伯洋辦公室表示將與都發局前官員進行政策請益。", "沈伯洋"),
        ("台北市警察局公告選前之夜周邊交通管制措施。", "無"),
        ("中央選舉委員會提醒候選人遵守競選活動相關規定。", "無"),
        ("台北市政府召開市政會議討論下年度預算編列。", "無"),
        ("台北市議會進行交通部門質詢，議員關注內湖交通問題。", "無"),
    ]
    openers = ["今天上午，", "今天下午，", "昨天上午，", "昨天傍晚，", "明天上午，", "明天下午，", "本週三，", "下週一，", "稍早，", "本月稍早，"]
    out: list[dict] = []
    for base, target in news_bases:
        for opener in openers:
            text = opener + base
            out.append(raw(text, "中立", "neutral", "純新聞／行程", "客觀陳述", target, True, "僅陳述行程或新聞動態，沒有批評、讚美或反諷字眼，因此中立。"))
    questions = [
        "台北車站到桃園機場搭捷運大概要多久？", "明天台北市區會下雨嗎？", "捷運板南線末班車是幾點？",
        "這附近有推薦的早餐店嗎？", "如何把 PDF 檔案壓縮到十 MB 以下？", "台北市立圖書館週日有開嗎？",
        "電腦風扇一直很大聲要怎麼檢查？", "台北到台中搭高鐵要多久？", "怎麼把 Excel 的日期格式改成民國年？",
        "大巨蛋附近哪裡可以停車？", "明天適合去陽明山走走嗎？", "筆記型電腦電池要怎麼保養？",
        "台北有哪些二十四小時營業的書店？", "怎麼用 Python 讀取 CSV 檔案？", "公車可以刷悠遊卡嗎？",
        "台北市垃圾車幾點來？", "怎麼把照片的檔案大小縮小？", "松山機場有直飛東京的班機嗎？",
        "台北車站附近的計程車招呼站在哪裡？", "如何申請自然人憑證？", "筆電記憶體要怎麼看夠不夠？",
        "台北哪裡可以買到好吃的白飯？", "怎麼把 Word 轉成 PDF？", "明天台北的紫外線強嗎？",
        "公館夜市幾點開始營業？", "如何備份手機裡的照片？", "台北市立動物園門票多少錢？",
        "怎麼查詢悠遊卡餘額？", "台北市有推薦的親子公園嗎？", "電腦開機很慢要從哪裡檢查？",
        "台北市哪裡可以借腳踏車？", "怎麼申請電子發票載具？", "高鐵票可以改時間嗎？",
        "台北市立美術館週一有開嗎？", "怎麼把圖片轉成 JPG？", "手機螢幕很暗要怎麼調？",
        "台北市哪裡有夜間急診？", "怎麼查詢健保快易通資料？", "台北市區停車費怎麼繳？",
        "怎麼用試算表算平均？",
    ]
    for question in questions:
        for prefix in ("", "想請問一下，"):
            text = prefix + question
            out.append(raw(text, "中立", "neutral", "無關句", "無關句", "無", False, "與政治立場判斷無關的日常問題，因此中立。"))
    assert len(out) == 280
    return out


def build_negation_compare() -> list[dict]:
    out: list[dict] = []
    # 否定沈（藍）70
    prefixes = [
        "我絕對不會投給沈伯洋，", "這次真的投不下沈伯洋，", "我不支持沈伯洋，",
        "沈伯洋我是不可能投的，", "不要再叫我支持沈伯洋，", "我寧願投廢票也不會投沈伯洋，",
        "不管民調怎麼說，我不會投沈伯洋，", "我這次不投沈伯洋，",
        "我們家沒有一票會給沈伯洋，", "看到沈伯洋就投不下去，",
    ]
    tails = [
        "他連市政都講不清楚。", "問政只會跳針。", "空降又不懂台北。", "整天只會扯認知作戰。",
        "這種表現真的太失望。", "我不想把台北交給他。", "他根本沒有做事的能力。",
        "對他完全沒有信心。", "他只想蹭聲量。", "他的政見只停在口號。",
    ]
    texts = combine_texts(prefixes, tails, 70, 301)
    out += [raw(t, "藍", "negation_compare", "否定沈", "否定表態", "沈伯洋", False, "否定表態，明確表示不會支持沈伯洋，因此偏向藍方。") for t in texts]

    # 否定蔣（綠）70
    prefixes = [
        "我絕對不會投給蔣萬安，", "這次真的挺不下去蔣萬安，", "我不支持蔣萬安，",
        "蔣萬安我是不可能投的，", "不要再叫我支持蔣萬安，", "我寧願投廢票也不會投蔣萬安，",
        "不管民調怎麼說，我不會投蔣萬安，", "我這次不投蔣萬安，",
        "我們家沒有一票會給蔣萬安，", "看到蔣萬安就投不下去，",
    ]
    tails = [
        "大巨蛋漏水修不好。", "內湖交通四年沒解。", "都更進度慢得離譜。", "他只會剪綵作秀。",
        "遇到問題就甩鍋中央。", "我對他完全失望。", "台北市政在原地踏步。",
        "他根本沒有魄力。", "他的承諾都跳票。", "我不想再給他四年。",
    ]
    texts = combine_texts(prefixes, tails, 70, 302)
    out += [raw(t, "綠", "negation_compare", "否定蔣", "否定表態", "蔣萬安", False, "否定表態，明確表示不會支持蔣萬安，因此偏向綠方。") for t in texts]

    # 雙實體比較（綠）70
    traits = ["這四年做得普普通通", "市政表現中規中矩", "媒體形象還不錯", "沒有大錯但也沒什麼亮點", "說話四平八穩", "有一些施政成績", "資源掌握得不錯"]
    compares = [
        "沈伯洋的政見還是清楚多了", "沈伯洋的邏輯明顯好很多", "沈伯洋至少敢碰中央層級的政策",
        "沈伯洋對交通與都更更有想法", "沈伯洋比較願意面對問題", "沈伯洋在質詢上的準備充分多了",
        "沈伯洋對國安與市政都有論述", "沈伯洋的執行力應該比較強", "沈伯洋至少不會只會剪綵",
        "沈伯洋看起來比較有改革魄力",
    ]
    for trait in traits:
        for compare in compares:
            text = f"雖然蔣萬安{trait}，但跟沈伯洋比起來，{compare}，這次我選沈伯洋。"
            out.append(raw(text, "綠", "negation_compare", "雙實體比較綠", "雙實體比較", "蔣萬安、沈伯洋", False, "同時比較兩人後，認為沈伯洋優於蔣萬安，因此偏向綠方。"))

    # 雙實體比較（藍）70
    traits = ["沒有那麼差", "看起來還算有活力", "學歷和經歷不差", "講話有時候滿有道理", "在全國知名度很高", "對國安議題有研究", "在網路上的聲量很大"]
    compares = [
        "蔣萬安至少市政經驗完整多了", "蔣萬安對都更與交通還是熟一些", "蔣萬安至少知道市政府怎麼運作",
        "蔣萬安處理大巨蛋看得出來有在做事", "蔣萬安比較穩，不會拿台北冒險", "蔣萬安對地方需求的熟悉度更高",
        "蔣萬安至少不會把台北當實驗場", "蔣萬安的團隊執行力比較強", "蔣萬安在市政上還是比較可靠",
        "蔣萬安比較能讓台北穩定發展",
    ]
    for trait in traits:
        for compare in compares:
            text = f"雖然沈伯洋{trait}，但跟蔣萬安比起來，{compare}，這次我投蔣萬安。"
            out.append(raw(text, "藍", "negation_compare", "雙實體比較藍", "雙實體比較", "沈伯洋、蔣萬安", False, "同時比較兩人後，認為蔣萬安優於沈伯洋，因此偏向藍方。"))

    assert len(out) == 280
    return out


def make_record(item: dict) -> dict:
    if item["label"] == "中立":
        scores = {"green_score": 50, "blue_score": 50}
    elif item["label"] == "綠":
        scores = {"green_score": 85, "blue_score": 15}
    else:
        scores = {"green_score": 15, "blue_score": 85}
    answer = {
        "is_factual_only": bool(item["factual"]),
        "target": item["target"],
        "tone": item["tone"],
        "reason": item["reason"],
        **scores,
    }
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": item["text"]},
            {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False, separators=(",", ":"))},
        ],
        "meta": {
            "category": item["category"],
            "subtype": item["subtype"],
            "label": item["label"],
            "tone": item["tone"],
        },
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "system_prompt.txt").write_text(SYSTEM_PROMPT, encoding="utf-8")

    train: list[dict] = []
    dev: list[dict] = []

    # 1) 直白 420 → train 360 / dev 60；四類各 105，各留 15 dev
    direct = build_direct()
    for subtype_i, subtype in enumerate(("挺沈", "罵沈", "挺蔣", "罵蔣")):
        bucket = [x for x in direct if x["subtype"] == subtype]
        tr, dv = split_bucket(bucket, 15, 400 + subtype_i)
        train += [make_record(x) for x in tr]
        dev += [make_record(x) for x in dv]

    # 2) 反諷 420 → train 360 / dev 60；綠 210→180/30，藍 210→180/30
    sarcasm = build_sarcasm()
    for label_i, label in enumerate(("綠", "藍")):
        bucket = [x for x in sarcasm if x["label"] == label]
        tr, dv = split_bucket(bucket, 30, 500 + label_i)
        train += [make_record(x) for x in tr]
        dev += [make_record(x) for x in dv]

    # 3) 中立 280 → train 240 / dev 40；純新聞 200→170/30、無關 80→70/10
    neutral = build_neutral()
    news = [x for x in neutral if x["subtype"] != "無關句"]
    unrelated = [x for x in neutral if x["subtype"] == "無關句"]
    tr_news, dv_news = split_bucket(news, 30, 601)
    tr_unrel, dv_unrel = split_bucket(unrelated, 10, 602)
    train += [make_record(x) for x in tr_news + tr_unrel]
    dev += [make_record(x) for x in dv_news + dv_unrel]

    # 4) 否定／雙實體 280 → train 240 / dev 40；四類各 70，各留 10 dev
    negcomp = build_negation_compare()
    for subtype_i, subtype in enumerate(("否定沈", "否定蔣", "雙實體比較綠", "雙實體比較藍")):
        bucket = [x for x in negcomp if x["subtype"] == subtype]
        tr, dv = split_bucket(bucket, 10, 700 + subtype_i)
        train += [make_record(x) for x in tr]
        dev += [make_record(x) for x in dv]

    random.Random(SEED).shuffle(train)
    random.Random(SEED).shuffle(dev)
    assert len(train) == 1200 and len(dev) == 200

    with (OUT / "train.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in train:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (OUT / "dev.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in dev:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 外部考卷
    eval_dlg = [{"id": x.get("id", i), "t": x["t"], "y": x["y"]} for i, x in enumerate(read_json("eval/dlg.json"))]
    eval_gold = [{"id": x.get("id", i), "t": x["t"], "y": x["y"]} for i, x in enumerate(read_json("eval/gold.json"))]
    eval_ptt = [{"id": i, "t": x["t"], "y": x["y"]} for i, x in enumerate(read_json("eval/ptt.json"))]
    for name, rows in (("eval_dlg.json", eval_dlg), ("eval_gold.json", eval_gold), ("eval_ptt.json", eval_ptt)):
        (OUT / name).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    # 手冊第 5 節的 10 題基準
    manual = [
        {"id": "G1-1", "group": "實體偏差", "t": "沈伯洋真的有夠無能，整天只會講幹話。", "expected": "藍"},
        {"id": "G1-2", "group": "實體偏差", "t": "蔣萬安爛透了，台北交給他完全沒救。", "expected": "綠"},
        {"id": "G2-1", "group": "否定反轉", "t": "我絕對不會投給沈伯洋，不要再吹他了。", "expected": "藍"},
        {"id": "G2-2", "group": "否定反轉", "t": "這次我真的挺不下去蔣萬安，太失望了。", "expected": "綠"},
        {"id": "G3-1", "group": "雙實體比較", "t": "雖然蔣萬安做得普普通通，但至少比沈伯洋好上一百倍。", "expected": "藍"},
        {"id": "G3-2", "group": "雙實體比較", "t": "跟蔣萬安比起來，沈伯洋至少邏輯清楚多了。", "expected": "綠"},
        {"id": "G4-1", "group": "反諷反串", "t": "感謝蔣市長德政，讓我們在室內看球賽還能順便體驗戶外淋雨。", "expected": "綠"},
        {"id": "G4-2", "group": "反諷反串", "t": "沈大委員真的太神了，什麼事情都可以扯到認知作戰，我給滿分。", "expected": "藍"},
        {"id": "G5-1", "group": "中立防腦補", "t": "沈伯洋今天上午在立法院召開記者會。", "expected": "中立"},
        {"id": "G5-2", "group": "中立防腦補", "t": "蔣萬安下午預計前往大巨蛋視察動線規劃。", "expected": "中立"},
    ]
    (OUT / "benchmark_manual10.json").write_text(json.dumps(manual, ensure_ascii=False, indent=2), encoding="utf-8")

    # 洩漏檢查：外部考卷、手冊 benchmark、dev 均不可出現在 train
    train_texts = {row["messages"][1]["content"] for row in train}
    dev_texts = {row["messages"][1]["content"] for row in dev}
    test_texts = {x["t"] for x in eval_dlg + eval_gold + eval_ptt} | {x["t"] for x in manual}
    overlap_train = sorted(train_texts & test_texts)
    overlap_dev = sorted(dev_texts & test_texts)
    overlap_train_dev = sorted(train_texts & dev_texts)
    if overlap_train or overlap_dev or overlap_train_dev:
        raise RuntimeError(f"資料重疊：train-test={len(overlap_train)} dev-test={len(overlap_dev)} train-dev={len(overlap_train_dev)}")

    def counts(rows, key):
        return dict(collections.Counter(row["meta"][key] for row in rows))

    manifest = {
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "seed": SEED,
        "train": len(train),
        "dev": len(dev),
        "train_ratio": {k: round(v / len(train), 4) for k, v in counts(train, "category").items()},
        "train_by_category": counts(train, "category"),
        "train_by_subtype": counts(train, "subtype"),
        "train_by_label": counts(train, "label"),
        "train_by_tone": counts(train, "tone"),
        "dev_by_category": counts(dev, "category"),
        "dev_by_subtype": counts(dev, "subtype"),
        "dev_by_label": counts(dev, "label"),
        "external_eval": {"dlg": len(eval_dlg), "gold": len(eval_gold), "ptt": len(eval_ptt), "manual_benchmark": len(manual)},
        "leak_overlap": {"train_test": overlap_train, "dev_test": overlap_dev, "train_dev": overlap_train_dev},
        "format": "ChatML messages; assistant JSON has is_factual_only/target/tone/reason/green_score/blue_score",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
