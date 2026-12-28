// UnivProject 期末簡報產生器（pptxgenjs）
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const { applyTheme } = require("/mnt/skills/public/pptx/scripts/apply_theme.js");

const OUT = process.argv[2] || "/home/claude/work/deck.pptx";
const NOTES = JSON.parse(fs.readFileSync("/home/claude/work/notes.json", "utf8"));
const TIMES = fs.existsSync("/home/claude/work/times.json") ? JSON.parse(fs.readFileSync("/home/claude/work/times.json", "utf8")) : {};
const REPO = "/home/claude/univproject/";
const F = "Microsoft JhengHei";
const MONO = "Consolas";

const THEME = {
  name: "Freeway",
  headFontFace: F, bodyFontFace: F,
  colors: {
    dk1: "17212B", lt1: "FFFFFF", dk2: "2C3E50", lt2: "EEF2F5",
    accent1: "F2A900", accent2: "2E9E5B", accent3: "D64545", accent4: "3A7CA5",
    accent5: "7A8B99", accent6: "8E5CC4", hlink: "3A7CA5", folHlink: "7A8B99",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.title = "國道車速預測：聯邦學習 × 差分隱私 × 5G MEC";
pres.author = process.env.STUDENT_NAME || "";
pres.theme = { headFontFace: F, bodyFontFace: F };
const C = pres.SchemeColor;

// ---------- 版面 ----------
pres.defineSlideMaster({
  title: "DARK", background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.4, fontSize: 54, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.55, w: 11.7, h: 0.8, fontSize: 26, color: C.accent1, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.background1 },
  margin: [0.4, 0.6, 0.7, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 11.0, h: 0.8, fontSize: 32, bold: true, color: C.text1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "UnivProject｜智慧物聯網實務期末專題", options: { x: 0.6, y: 7.02, w: 6, h: 0.3, fontSize: 10, color: C.accent5, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: C.accent5, align: "right" },
});

// ---------- 小工具 ----------
const T = (s, text, o) => s.addText(text, Object.assign({ isTextBox: true, fontSize: 16, color: C.text1, margin: 0, valign: "top" }, o));
const circleNum = (s, n, x, y, d = 0.5, fill = C.accent1, color = C.text1) => {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: `marker ${n}` });
  T(s, String(n), { x, y, w: d, h: d, fontSize: d > 0.45 ? 18 : 14, bold: true, color, align: "center", valign: "middle" });
};
const card = (s, x, y, w, h, fill = C.background2, name = "card") =>
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: fill }, objectName: name });
const pill = (s, text, x, y, w, fill = C.accent1, color = C.text1, h = 0.36) => {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: h / 2, fill: { color: fill }, line: { color: fill }, objectName: "pill" });
  T(s, text, { x, y, w, h, fontSize: 13, bold: true, color, align: "center", valign: "middle" });
};
const cmdBox = (s, cmd, y = 6.25, x = 0.6, w = 12.1, h = 0.6) => {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: C.text1 }, line: { color: C.text1 }, objectName: "command box" });
  T(s, [{ text: "▶ ", options: { color: C.accent1 } }, { text: cmd, options: { color: C.background1 } }], { x: x + 0.2, y, w: w - 0.4, h, fontSize: 12, fontFace: MONO, valign: "middle" });
};
const caption = (s, text, y = 6.62, x = 0.6, w = 12.1) => T(s, text, { x, y, w, h: 0.3, fontSize: 11, color: C.accent5 });
const fmt = (sec) => `${Math.floor(sec / 60)}:${String(Math.round(sec % 60)).padStart(2, "0")}`;
function notes(s, key) {
  const n = NOTES[key]; const t = TIMES[key];
  let txt = t ? `（影片約 ${fmt(t[0])}–${fmt(t[1])}）\n` : "";
  txt += n.lead;
  if (n.demo) txt += "\n\n【切到程式畫面，邊操作邊講】\n" + n.demo + "\n\n【回到簡報】";
  s.addNotes(txt);
}
const content = (title, sec) => { const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: sec }); s.addText(title, { placeholder: "title" }); return s; };
const arrow = (s, x, y, w, h = 0, color = HEX.accent5) => s.addShape(pres.shapes.LINE, { x, y, w, h, line: { color, width: 2, endArrowType: "triangle" }, objectName: "arrow" });

// ---------- 1 封面 ----------
pres.addSection({ title: "開場" });
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "開場" });
  s.addText("國道車速預測", { placeholder: "title" });
  s.addText("聯邦學習 × 差分隱私 × 5G MEC", { placeholder: "body" });
  // 路面標線意象：一排短虛線
  for (let i = 0; i < 9; i++) s.addShape(pres.shapes.RECTANGLE, { x: 0.8 + i * 0.75, y: 1.45, w: 0.45, h: 0.08, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "lane mark" });
  T(s, "智慧物聯網實務　115 學年度第 1 學期　期末專題", { x: 0.8, y: 5.4, w: 11.7, h: 0.4, fontSize: 18, color: C.background2 });
  T(s, process.env.STUDENT_LINE || "資訊工程學系", { x: 0.8, y: 5.85, w: 11.7, h: 0.4, fontSize: 18, color: C.background2 });
  notes(s, "s1");
}

// ---------- 2 應用場域 ----------
pres.addSection({ title: "場域與需求" });
{
  const s = content("應用場域：國道 1 號北向的塞車預警", "場域與需求");
  const rows = [
    ["看到紅色才知道塞車", "路段變紅時，用路人往往已經來不及改道。"],
    ["資料集中就有風險", "各路段資料若全集中到一台伺服器，被攻破就全部外洩。"],
    ["預測要比路況快", "結果要在下一個 5 分鐘之前送到用路人手上。"],
  ];
  rows.forEach(([h, d], i) => {
    const y = 1.6 + i * 1.6;
    circleNum(s, i + 1, 0.6, y, 0.6);
    T(s, h, { x: 1.45, y: y - 0.02, w: 5.8, h: 0.5, fontSize: 22, bold: true });
    T(s, d, { x: 1.45, y: y + 0.5, w: 5.8, h: 0.8, fontSize: 16, color: C.text2 });
  });
  card(s, 7.7, 1.45, 5.0, 5.0, C.text1, "stats panel");
  [["32 台", "國道 1 號北向 VD 偵測器"], ["每 5 分鐘", "回報一次平均車速"], ["28 天", "連續資料（2024 年）"]].forEach(([n, l], i) => {
    const y = 1.75 + i * 1.55;
    T(s, n, { x: 8.1, y, w: 4.3, h: 0.8, fontSize: 40, bold: true, color: C.accent1 });
    T(s, l, { x: 8.1, y: y + 0.8, w: 4.3, h: 0.4, fontSize: 16, color: C.background2 });
  });
  notes(s, "s2");
}

// ---------- 3 需求 ----------
{
  const s = content("實際需求 → 系統要做到的四件事", "場域與需求");
  const items = [
    ["提前預測", "輸入最近 1 小時車速，輸出 +5／+10／+15 分鐘車速", "殘差 MLP"],
    ["資料不集中", "原始資料留在路邊，每台 VD 只上傳模型更新", "聯邦學習（Flower）"],
    ["保護個別紀錄", "模型更新也可能被反推，訓練時加入雜訊", "差分隱私 DP-SGD σ=1.1"],
    ["擋得住攻擊", "竄改、重送、冒用、設備被入侵", "HMAC・Ed25519・Multi-Krum"],
  ];
  items.forEach(([h, d, tag], i) => {
    const x = 0.6 + (i % 2) * 6.15, y = 1.5 + Math.floor(i / 2) * 2.55;
    card(s, x, y, 5.95, 2.3);
    circleNum(s, i + 1, x + 0.35, y + 0.35, 0.55);
    T(s, h, { x: x + 1.1, y: y + 0.35, w: 4.6, h: 0.55, fontSize: 22, bold: true, valign: "middle" });
    T(s, d, { x: x + 0.35, y: y + 1.05, w: 5.3, h: 0.6, fontSize: 16, color: C.text2 });
    pill(s, tag, x + 0.35, y + 1.7, Math.min(5.3, 0.6 + tag.length * 0.19), C.text1, C.accent1);
  });
  notes(s, "s3");
}

// ---------- 4 架構 ----------
pres.addSection({ title: "系統架構" });
{
  const s = content("系統架構：一輪聯邦學習怎麼跑", "系統架構");
  const tiers = [["路側 VD", 0.6, 4.75], ["5G 基地台＋MEC", 5.55, 4.75], ["交控中心雲端", 10.5, 2.2]];
  tiers.forEach(([t, x, w]) => T(s, t, { x, y: 1.4, w, h: 0.4, fontSize: 15, bold: true, color: C.accent5, align: "center" }));
  const boxes = [
    ["VD 本地訓練", "差分隱私 DP-SGD\nσ = 1.1", C.background2],
    ["HMAC 簽更新", "綁執行編號、輪次、\nVD 編號", C.background2],
    ["MEC 篩選聚合", "Multi-Krum\n篩掉異常更新", C.background2],
    ["安全聚合", "成對遮罩，\n雲端只看到總和", C.background2],
    ["更新全域模型", "Ed25519 簽章\n後下發", C.background2],
  ];
  const bw = 2.2, gap = 0.27;
  boxes.forEach(([h, d, f], i) => {
    const x = 0.6 + i * (bw + gap), y = 1.95;
    card(s, x, y, bw, 2.15, i === 2 || i === 3 ? "FFF4D6" : f, `step ${i + 1}`);
    circleNum(s, i + 1, x + 0.15, y + 0.15, 0.42);
    T(s, h, { x: x + 0.15, y: y + 0.7, w: bw - 0.3, h: 0.45, fontSize: 18, bold: true });
    T(s, d, { x: x + 0.15, y: y + 1.2, w: bw - 0.3, h: 0.85, fontSize: 14, color: C.text2 });
    if (i < 4) arrow(s, x + bw + 0.02, y + 1.07, gap - 0.04);
  });
  // 下行回送
  const xr = 0.6 + 4 * (bw + gap) + bw / 2, xl = 0.6 + bw / 2;
  s.addShape(pres.shapes.LINE, { x: xr, y: 4.1, w: 0, h: 0.55, line: { color: HEX.accent4, width: 2 }, objectName: "downlink 1" });
  s.addShape(pres.shapes.LINE, { x: xl, y: 4.65, w: xr - xl, h: 0, line: { color: HEX.accent4, width: 2 }, objectName: "downlink 2" });
  s.addShape(pres.shapes.LINE, { x: xl, y: 4.1, w: 0, h: 0.55, flipV: true, line: { color: HEX.accent4, width: 2, endArrowType: "triangle" }, objectName: "downlink 3" });
  T(s, "下行：全域模型經 MEC 以 5G 下發，VD 驗過 Ed25519 簽章才使用", { x: 2.2, y: 4.75, w: 9, h: 0.4, fontSize: 15, color: C.accent4, align: "center", bold: true });
  card(s, 0.6, 5.45, 12.1, 1.0, C.text1, "key idea");
  T(s, [{ text: "為什麼分兩層：", options: { bold: true, color: C.accent1 } }, { text: "Multi-Krum 要看個別更新、安全聚合不讓伺服器看個別更新，單層只能二選一；放到 MEC 和雲端兩層就能同時用。", options: { color: C.background1 } }], { x: 0.9, y: 5.45, w: 11.5, h: 1.0, fontSize: 15, valign: "middle" });
  notes(s, "s4");
}

// ---------- 5 資料與模型 ----------
{
  const s = content("資料與模型", "系統架構");
  const steps = ["高公局 VD 開放資料\n（每分鐘一筆）", "彙整成 5 分鐘車速\n補短缺口", "輸入最近 1 小時\n的車速", "殘差 MLP\n預測車速變化量"];
  steps.forEach((t, i) => {
    const x = 0.6 + i * 3.1;
    card(s, x, 1.5, 2.75, 1.5, i === 3 ? C.text1 : C.background2, `pipeline ${i + 1}`);
    T(s, t, { x: x + 0.15, y: 1.5, w: 2.45, h: 1.5, fontSize: 17, bold: true, align: "center", valign: "middle", color: i === 3 ? C.background1 : C.text1 });
    if (i < 3) arrow(s, x + 2.78, 2.25, 0.29);
  });
  // 時間切分
  T(s, "依時間切開，不隨機打散", { x: 0.6, y: 3.55, w: 6, h: 0.45, fontSize: 20, bold: true });
  s.addShape(pres.shapes.RECTANGLE, { x: 0.6, y: 4.2, w: 4.8, h: 0.7, fill: { color: C.accent4 }, line: { color: C.accent4 }, objectName: "train bar" });
  s.addShape(pres.shapes.RECTANGLE, { x: 5.4, y: 4.2, w: 1.2, h: 0.7, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "test bar" });
  T(s, "前 80% 訓練（約 22 天）", { x: 0.6, y: 4.2, w: 4.8, h: 0.7, fontSize: 15, bold: true, color: C.background1, align: "center", valign: "middle" });
  T(s, "後 20% 測試", { x: 5.4, y: 4.2, w: 1.2, h: 0.7, fontSize: 13, bold: true, align: "center", valign: "middle" });
  T(s, "相鄰 5 分鐘的車速幾乎一樣，打散會讓成績虛高；標準化參數也只用訓練段計算。", { x: 0.6, y: 5.1, w: 6.0, h: 0.9, fontSize: 16, color: C.text2 });
  // 模型卡
  card(s, 7.2, 3.55, 5.5, 2.75, C.background2, "model card");
  T(s, "模型很小，適合放在路邊", { x: 7.5, y: 3.75, w: 5, h: 0.45, fontSize: 20, bold: true });
  T(s, "1,569", { x: 7.5, y: 4.25, w: 2.6, h: 0.9, fontSize: 44, bold: true, color: C.accent4 });
  T(s, "個參數\n14 → 32 → 32 → 1", { x: 10.0, y: 4.35, w: 2.6, h: 0.8, fontSize: 15, color: C.text2 });
  T(s, "預測「變化量」而不是車速本身，加了差分隱私後仍能贏過基準。", { x: 7.5, y: 5.3, w: 5.0, h: 0.85, fontSize: 15, color: C.text2 });
  caption(s, "資料來源：交通部高速公路局交通資料庫 VD 歷史資料（MOTC v2.0）");
  notes(s, "s5");
}

// ---------- 6 Demo 1 即時網頁 ----------
pres.addSection({ title: "Demo" });
{
  const s = content("Demo 1：即時車速預測網頁", "Demo");
  s.addImage({ path: REPO + "docs/reports/final_demo_2026-12-22/02_forecast_live_169.png", x: 0.6, y: 1.35, w: 7.4, h: 4.39, objectName: "forecast web screenshot" });
  pill(s, "DEMO", 8.4, 1.4, 1.2);
  const io = [["輸入", "高公局最新 VD 資料（最近約 70 分鐘）"], ["處理", "彙整 5 分鐘車速 → 全域模型預測"], ["輸出", "每個路段現在與下一段車速，依順暢／車多／壅塞上色"], ["運用", "一句話提醒哪段可能變慢，可推到可變資訊標誌或導航"]];
  io.forEach(([k, v], i) => {
    const y = 2.0 + i * 0.95;
    T(s, k, { x: 8.4, y, w: 0.9, h: 0.4, fontSize: 18, bold: true, color: C.accent4 });
    T(s, v, { x: 9.3, y, w: 3.4, h: 0.85, fontSize: 15 });
  });
  caption(s, "畫面：2026-12-22 10:48 在桌機實際執行的結果（32 台 VD 模型，DP σ=1.1）", 5.82);
  cmdBox(s, "python scripts/forecast_web.py --run-dir results/20261121-164226/dp_sigma1.1_seed1 --data-dir data/processed_28d_32", 6.25);
  notes(s, "s6");
}

// ---------- 7 Demo 1 回測 ----------
{
  const s = content("Demo 1：回測，預測和實際差多少", "Demo");
  const cats = ["08:00", "08:05", "08:10"];
  const mk = (x, title, pred, act) => s.addChart(pres.charts.BAR, [{ name: "預測", labels: cats, values: pred }, { name: "實際", labels: cats, values: act }], {
    x, y: 1.35, w: 5.9, h: 3.85, barDir: "col", barGapWidthPct: 60,
    chartColors: [HEX.accent1, HEX.accent5], showTitle: true, title, titleFontSize: 16, titleColor: HEX.dk1, titleFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 12, dataLabelColor: HEX.dk2, dataLabelFontFace: "+mn-lt", dataLabelFormatCode: "0.0",
    showLegend: true, legendPos: "b", legendFontSize: 13, legendFontFace: "+mn-lt", legendColor: HEX.dk2,
    catAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 13, catAxisLabelFontFace: "+mn-lt",
    valAxisLabelColor: HEX.accent5, valAxisLabelFontSize: 11, valAxisLabelFontFace: "+mn-lt", valAxisMinVal: 0, valAxisMaxVal: 100,
    valAxisTitle: "km/h", showValAxisTitle: true, valAxisTitleFontSize: 11, valAxisTitleColor: HEX.accent5,
    valGridLine: { color: "E3E8EC", size: 0.5 }, catGridLine: { style: "none" }, objectName: title,
  });
  mk(0.6, "10.1K　順暢路段", [85.9, 85.6, 85.5], [85.3, 90.2, 88.5]);
  mk(6.8, "26.8K　壅塞路段", [18.6, 22.9, 27.3], [13.7, 14.4, 15.8]);
  card(s, 0.6, 5.3, 12.1, 0.8, "FCE9E9", "weakness callout");
  T(s, [{ text: "主要弱點：", options: { bold: true, color: C.accent3 } }, { text: "順暢時誤差只有幾 km/h；塞車時模型以為很快會恢復，預測回升比實際快。" }], { x: 0.85, y: 5.3, w: 11.6, h: 0.8, fontSize: 16, valign: "middle" });
  cmdBox(s, 'python scripts/forecast_live.py --run-dir ... --data-dir data/processed_28d_32 --at "2024-03-29 08:00"', 6.25);
  notes(s, "s7");
}

// ---------- 8 Demo 2 資安 ----------
{
  const s = content("Demo 2：資安事件紀錄，正常 vs 攻擊", "Demo");
  const ev = [["bad_record_mac", 0, 5], ["size_anomaly", 7, 0], ["unknown_node", 7, 0], ["duplicate_from_node", 5, 0], ["blocked_while_locked", 3, 0], ["flood", 2, 0], ["bad_model_signature", 0, 1], ["replay", 1, 0], ["lockout", 1, 0], ["id_binding_mismatch", 1, 0], ["bad_shape", 1, 0]].reverse();
  s.addChart(pres.charts.BAR, [{ name: "warning", labels: ev.map(e => e[0]), values: ev.map(e => e[1]) }, { name: "fatal", labels: ev.map(e => e[0]), values: ev.map(e => e[2]) }], {
    x: 0.6, y: 1.3, w: 7.2, h: 4.85, barDir: "bar", barGrouping: "stacked", barGapWidthPct: 45,
    chartColors: [HEX.accent1, HEX.accent3], showTitle: true, title: "攻擊情境的異常事件（筆）", titleFontSize: 16, titleColor: HEX.dk1, titleFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "ctr", dataLabelFormatCode: "0;;;", dataLabelFontSize: 12, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
    showLegend: true, legendPos: "b", legendFontSize: 12, legendFontFace: "+mn-lt", legendColor: HEX.dk2,
    catAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt", valAxisHidden: true,
    valGridLine: { style: "none" }, catGridLine: { style: "none" }, objectName: "security events chart",
  });
  const stats = [["48 / 48", "正常情境：全部收下，0 警告", C.accent2], ["34 筆", "攻擊情境：11 類異常，其中 6 筆 fatal", C.accent3], ["7～8 份", "攻擊下每輪仍收下的合法更新（共 8 台）", C.accent4]];
  stats.forEach(([n, l, col], i) => {
    const y = 1.45 + i * 1.55;
    T(s, n, { x: 8.3, y, w: 4.4, h: 0.75, fontSize: 36, bold: true, color: col });
    T(s, l, { x: 8.3, y: y + 0.75, w: 4.4, h: 0.6, fontSize: 15, color: C.text2 });
  });
  cmdBox(s, "python scripts/security_demo.py --out results/security_demo　　（8 台 VD、6 輪、不需網路）", 6.25);
  notes(s, "s8");
}

// ---------- 9 攻擊對照 ----------
{
  const s = content("每種攻擊怎麼被發現", "Demo");
  const H = (t) => ({ text: t, options: { bold: true, color: HEX.lt1, fill: { color: HEX.dk1 }, fontSize: 15 } });
  const rows = [
    ["中間人改了一個位元組", "記錄層 MAC 驗不過", "bad_record_mac（fatal）"],
    ["同一包重送／拿舊封包重送", "序號重複；舊封包的會期金鑰已換", "replay"],
    ["沒註冊的節點冒用 VD 2", "未登記節點，連續 3 次失敗就鎖定", "unknown_node、lockout"],
    ["被入侵的 VD 一輪灌 6 份", "流量統計，只收第一份", "flood、duplicate_from_node"],
    ["送 10 倍大的更新", "大小與形狀不對，不聚合", "size_anomaly、bad_shape"],
    ["竄改下發的全域模型", "VD 驗 Ed25519 簽章失敗，不使用", "bad_model_signature（fatal）"],
    ["偷到 VD 4 金鑰冒充", "加密與 HMAC 都過，但節點綁定對不上", "id_binding_mismatch"],
  ].map((r, i) => r.map((c, j) => ({ text: c, options: { fontSize: 14, color: HEX.dk1, bold: j === 0, fontFace: j === 2 ? MONO : undefined, fill: { color: i % 2 ? HEX.lt1 : HEX.lt2 } } })));
  s.addTable([[H("攻擊"), H("怎麼發現"), H("紀錄事件")], ...rows], { x: 0.6, y: 1.35, w: 12.1, colW: [3.6, 4.6, 3.9], rowH: 0.6, border: { type: "solid", pt: 0.5, color: "D5DCE2" }, valign: "middle", margin: [0, 0.12, 0, 0.12], objectName: "attack table" });
  caption(s, "來源：scripts/security_demo.py 攻擊情境（第 1～6 輪各一種攻擊）", 6.35);
  notes(s, "s9");
}

// ---------- 10 結果：準確度 ----------
pres.addSection({ title: "結果" });
{
  const s = content("結果 1：加了差分隱私，仍比基準好約 10%", "結果");
  s.addChart(pres.charts.BAR, [{ name: "MAE", labels: ["naive 基準\n（下一段＝現在）", "聯邦學習＋DP\n全域模型", "＋本地微調"], values: [2.429, 2.183, 2.116] }], {
    x: 0.6, y: 1.35, w: 7.0, h: 4.95, barDir: "col", barGapWidthPct: 55,
    chartColors: [HEX.accent5, HEX.accent1, HEX.accent2],
    showTitle: true, title: "測試 MAE（km/h，越低越好）", titleFontSize: 16, titleColor: HEX.dk1, titleFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 14, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
    showLegend: false, catAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 13, catAxisLabelFontFace: "+mn-lt",
    valAxisMinVal: 0, valAxisMaxVal: 3, valAxisLabelColor: HEX.accent5, valAxisLabelFontSize: 11, valAxisLabelFontFace: "+mn-lt", valAxisLabelFormatCode: "0.0",
    valGridLine: { color: "E3E8EC", size: 0.5 }, catGridLine: { style: "none" }, objectName: "accuracy chart",
  });
  T(s, "−10%", { x: 8.1, y: 1.5, w: 4.6, h: 1.1, fontSize: 60, bold: true, color: C.accent1 });
  T(s, "全域模型 2.183 vs naive 2.429\n32 台 VD・28 天・σ=1.1・3 seed", { x: 8.1, y: 2.65, w: 4.6, h: 0.9, fontSize: 15, color: C.text2 });
  card(s, 8.1, 3.85, 4.6, 2.3, C.background2, "dp cost");
  T(s, "差分隱私的代價", { x: 8.35, y: 4.0, w: 4.1, h: 0.45, fontSize: 18, bold: true });
  T(s, "8 週、南向 32 台：有 DP 1.777、無 DP 1.768，多 0.009（p = 0.067）。不顯著，但不說成沒有代價。", { x: 8.35, y: 4.5, w: 4.1, h: 1.5, fontSize: 15, color: C.text2 });
  caption(s, "評估：每台 VD 依時間前 80% 訓練、後 20% 測試；naive＝把現在的車速當成下一段的預測", 6.45);
  notes(s, "s10");
}

// ---------- 11 結果：攻擊 ----------
{
  const s = content("結果 2：設備被入侵時，聚合方法決定成敗", "結果");
  const cards = [
    ["≈ 296", "3 台 VD 被入侵（有合法金鑰）＋一般 FedAvg 平均", "模型壞掉", C.accent3],
    ["2.23", "同一情境改用中位數／截尾平均", "仍贏 naive 8%", C.accent2],
    ["2.22", "10 台被入侵時 Multi-Krum（3 個 seed）", "最好", C.accent2],
    ["2.291", "全部防禦開啟，同時 3 台入侵＋10% 竄改＋10% 斷線", "仍贏 naive 5.7%", C.accent2],
  ];
  cards.forEach(([n, d, verdict, col], i) => {
    const x = 0.6 + (i % 2) * 6.15, y = 1.4 + Math.floor(i / 2) * 2.45;
    card(s, x, y, 5.95, 2.2);
    T(s, n, { x: x + 0.35, y: y + 0.25, w: 2.9, h: 0.95, fontSize: 44, bold: true, color: col });
    pill(s, verdict, x + 3.4, y + 0.5, 2.25, col, C.background1);
    T(s, d, { x: x + 0.35, y: y + 1.25, w: 5.3, h: 0.8, fontSize: 15, color: C.text2 });
  });
  caption(s, "MAE（km/h）。32 台 VD、28 天、DP σ=1.1；10 個 seed、Holm 校正。另：25% 上傳被竄改又沒驗證時 2.787（輸 naive），加 HMAC 後全被拒絕", 6.35);
  notes(s, "s11");
}

// ---------- 12 5G 架構 ----------
pres.addSection({ title: "5G 導入" });
{
  const s = content("5G 導入：VD → 基地台旁的 MEC → 交控中心", "5G 導入");
  s.addImage({ path: REPO + "docs/figures/fig3_1_5g_architecture.png", x: 0.6, y: 1.3, w: 9.3, h: 5.26, objectName: "5G architecture figure" });
  const tags = [["mMTC", "VD → MEC\n模型更新 6,308 B／輪", C.accent4], ["eMBB", "雲端 → VD\n簽章全域模型 6,340 B", C.accent2], ["URLLC 切片", "MEC → 標誌、車輛\n預測推播 224 B／5 分鐘", C.accent3]];
  tags.forEach(([h, d, col], i) => {
    const y = 1.45 + i * 1.75;
    pill(s, h, 10.2, y, 2.4, col, C.background1, 0.42);
    T(s, d, { x: 10.2, y: y + 0.55, w: 2.5, h: 0.95, fontSize: 14, color: C.text2 });
  });
  caption(s, "圖 3.1。專題使用離線資料集，此為實際部署規劃；每 16 台 VD 一台 MEC，雲端每輪收到 32 份 → 2 份", 6.62);
  notes(s, "s12");
}

// ---------- 13 為何 5G ----------
{
  const s = content("為何選 5G：每輪通訊時間比一比", "5G 導入");
  const rows = [["5G URLLC 切片", 0.0192, "19 ms"], ["5G eMBB", 0.0252, "25 ms"], ["5G 壅塞（1 Mbit/s）", 1.7, "1.7 秒"], ["LoRaWAN SF7", 73.4 * 60, "73 分鐘"], ["LoRaWAN SF12", 40.5 * 3600, "40.5 小時"]];
  const x0 = 3.0, W = 4.6, lo = -2, hi = 5.5; // log10 秒
  const X = (v) => x0 + (Math.log10(v) - lo) / (hi - lo) * W;
  T(s, "32 台 VD 每輪上傳＋下發（對數尺度）", { x: 0.6, y: 1.4, w: 7.4, h: 0.4, fontSize: 16, bold: true });
  rows.forEach(([name, v, lab], i) => {
    const y = 2.05 + i * 0.72, isLora = name.startsWith("LoRa");
    T(s, name, { x: 0.6, y, w: 2.3, h: 0.5, fontSize: 14, valign: "middle", align: "right" });
    s.addShape(pres.shapes.RECTANGLE, { x: x0, y: y + 0.08, w: Math.max(0.05, X(v) - x0), h: 0.34, fill: { color: isLora ? C.accent3 : C.accent2 }, line: { color: isLora ? C.accent3 : C.accent2 }, objectName: `bar ${name}` });
    T(s, lab, { x: X(v) + 0.08, y, w: 1.4, h: 0.5, fontSize: 14, bold: true, valign: "middle", color: isLora ? C.accent3 : C.accent2 });
  });
  const xt = X(300);
  s.addShape(pres.shapes.LINE, { x: xt, y: 1.95, w: 0, h: 3.65, line: { color: HEX.dk1, width: 1.5, dashType: "dash" }, objectName: "5 min threshold" });
  T(s, "資料週期 5 分鐘", { x: xt - 0.9, y: 5.65, w: 1.8, h: 0.35, fontSize: 12, align: "center", color: C.text2 });
  card(s, 9.0, 1.4, 3.7, 2.85, C.background2, "reasons");
  T(s, "選 5G 的理由", { x: 9.25, y: 1.55, w: 3.3, h: 0.45, fontSize: 18, bold: true });
  T(s, [
    { text: "大量設備：mMTC 連線密度每 km² 100 萬台", options: { bullet: true, breakLine: true } },
    { text: "網路切片：預測推播和一般流量隔離", options: { bullet: true, breakLine: true } },
    { text: "MEC 放在基地台旁，就近推論", options: { bullet: true } },
  ], { x: 9.25, y: 2.05, w: 3.3, h: 2.1, fontSize: 14, color: C.text2, paraSpaceAfter: 6 });
  card(s, 9.0, 4.45, 3.7, 1.6, C.text1, "bottleneck");
  T(s, [{ text: "瓶頸不在無線\n", options: { bold: true, color: C.accent1, fontSize: 17 } }, { text: "推播 224 B 只要 4 ms，但開放資料平均晚 4.2 分鐘才發布。", options: { color: C.background1 } }], { x: 9.25, y: 4.55, w: 3.3, h: 1.45, fontSize: 14, valign: "middle" });
  cmdBox(s, "python scripts/fiveg_budget.py　　（依 ITU-R M.2410 最低需求估算，規劃值非實測）", 6.25);
  notes(s, "s13");
}

// ---------- 14 MEC 結果 ----------
{
  const s = content("兩層 MEC 架構：真實資料實驗結果", "5G 導入");
  const H = (t) => ({ text: t, options: { bold: true, color: HEX.lt1, fill: { color: HEX.dk1 }, fontSize: 16 } });
  const cell = (t, o = {}) => ({ text: t, options: Object.assign({ fontSize: 16, color: HEX.dk1 }, o) });
  const rows = [
    [cell("沒有攻擊", { bold: true }), cell("2.185（FedAvg）"), cell("2.183　雲端每輪 32 份 → 2 份（少 94%）", { bold: true, color: HEX.accent2 })],
    [cell("6 台入侵，分散在兩個轄區", { bold: true }), cell("722（Multi-Krum f=3 壞掉）", { color: HEX.accent3, bold: true }), cell("2.172　每台 MEC 各擋 3 台", { bold: true, color: HEX.accent2 })],
    [cell("10% 上行遺失＋5% 基地台斷線", { bold: true }), cell("—"), cell("2.180（和沒斷線差異不顯著）")],
    [cell("斷線 10 輪", { bold: true }), cell("退回 naive：+0.244"), cell("沿用舊全域模型：+0.014", { bold: true, color: HEX.accent2 })],
  ].map((r, i) => r.map(c => { c.options.fill = { color: i % 2 ? HEX.lt1 : HEX.lt2 }; return c; }));
  s.addTable([[H("情境"), H("單層"), H("兩層 MEC")], ...rows], { x: 0.6, y: 1.45, w: 12.1, colW: [3.6, 3.4, 5.1], rowH: 0.85, border: { type: "solid", pt: 0.5, color: "D5DCE2" }, valign: "middle", margin: [0, 0.15, 0, 0.15], objectName: "mec table" });
  card(s, 0.6, 5.85, 12.1, 0.62, "FCE9E9", "mec limit");
  T(s, [{ text: "擋不住的情況：", options: { bold: true, color: C.accent3 } }, { text: "同一個 16 台轄區有 8 台被入侵（一半）時，兩層和單層都會壞。" }], { x: 0.85, y: 5.85, w: 11.6, h: 0.62, fontSize: 15, valign: "middle" });
  caption(s, "MAE（km/h）。32 台國道 1 號北向 VD、28 天、DP σ=1.1、20 輪、3 個 seed；numpy 版 DP-SGD（2026-12-21）", 6.6);
  notes(s, "s14");
}

// ---------- 15 限制 ----------
pres.addSection({ title: "結論" });
{
  const s = content("限制與下一步", "結論");
  card(s, 0.6, 1.4, 5.95, 5.0, "FCE9E9", "limits card");
  T(s, "目前的限制", { x: 0.9, y: 1.6, w: 5.4, h: 0.5, fontSize: 22, bold: true, color: C.accent3 });
  const lim = ["同一轄區一半 VD 被入侵時擋不住", "塞車時預測回升太快；車速低於 60 km/h 時，國道 1 號與 3 號都還輸 naive", "5G 延遲與頻寬是依規格估算，不是實測"];
  lim.forEach((t, i) => { const y = 2.3 + i * 1.3; circleNum(s, "!", 0.9, y, 0.42, C.accent3, C.background1); T(s, t, { x: 1.5, y: y - 0.04, w: 4.8, h: 1.1, fontSize: 16 }); });
  card(s, 6.75, 1.4, 5.95, 5.0, "E6F4EC", "next card");
  T(s, "下一步", { x: 7.05, y: 1.6, w: 5.4, h: 0.5, fontSize: 22, bold: true, color: C.accent2 });
  const nxt = ["在一到兩個基地台試點，量測實際延遲", "改善塞車時的預測", "加入路口攝影機，只上傳辨識後的數字，不上傳影像"];
  nxt.forEach((t, i) => { const y = 2.3 + i * 1.3; circleNum(s, i + 1, 7.05, y, 0.42, C.accent2, C.background1); T(s, t, { x: 7.65, y: y - 0.04, w: 4.8, h: 1.1, fontSize: 16 }); });
  notes(s, "s15");
}

// ---------- 16 結論 ----------
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "結論" });
  T(s, "三個重點", { x: 0.8, y: 0.7, w: 11.7, h: 0.8, fontSize: 36, bold: true, color: C.background1 });
  const pts = ["原始資料不離開路邊，預測仍比 naive 好約 10%", "竄改、重送、冒用、設備被入侵都有紀錄，大部分可以擋下", "5G＋MEC 讓訓練和即時推論分層，每輪通訊估計約 25 ms"];
  pts.forEach((t, i) => { const y = 1.9 + i * 1.15; circleNum(s, i + 1, 0.8, y, 0.6); T(s, t, { x: 1.65, y, w: 10.8, h: 0.6, fontSize: 22, color: C.background1, valign: "middle" }); });
  T(s, "謝謝聆聽　Q & A", { x: 0.8, y: 5.6, w: 11.7, h: 0.9, fontSize: 36, bold: true, color: C.accent1 });
  T(s, "程式：github.com/austenjuan2222/UnivProject", { x: 0.8, y: 6.5, w: 11.7, h: 0.4, fontSize: 14, color: C.accent5 });
  notes(s, "s16");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
