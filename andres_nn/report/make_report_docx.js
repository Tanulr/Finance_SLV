const fs = require('fs');
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, AlignmentType,
        LevelFormat, BorderStyle, HeadingLevel } = require('docx');
const F = "Times New Roman", SZ = 24, DOUBLE = { line: 480 }, SINGLE = { line: 240 };
// inline **bold** support
function runs(t) { return t.split(/(\*\*[^*]+\*\*)/).filter(Boolean).map(s =>
  s.startsWith("**") ? new TextRun({ text: s.slice(2, -2), bold: true, font: F, size: SZ }) : new TextRun({ text: s, font: F, size: SZ })); }
const P = t => new Paragraph({ children: runs(t), spacing: { ...DOUBLE, after: 0 }, indent: { firstLine: 720 } });
const H1 = t => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, bold: true, font: F, size: SZ })] });
const H2 = t => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t, bold: true, font: F, size: SZ })] });
const B = t => new Paragraph({ numbering: { reference: "bul", level: 0 }, children: runs(t), spacing: { ...DOUBLE, after: 0 } });
const border = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
function table(rows, widths) {
  const total = widths.reduce((a, b) => a + b, 0);
  return new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: rows.map((r, i) => new TableRow({ children: r.map((c, j) => new TableCell({
      width: { size: widths[j], type: WidthType.DXA }, borders: { top: border, bottom: border, left: border, right: border },
      margins: { top: 40, bottom: 40, left: 80, right: 80 },
      children: [new Paragraph({ spacing: { ...SINGLE, after: 0 }, alignment: j === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
        children: [new TextRun({ text: c, font: F, size: SZ, bold: i === 0 })] })] })) })) });
}
const caption = t => new Paragraph({ spacing: { ...DOUBLE, before: 120, after: 0 }, children: [new TextRun({ text: t, italics: true, font: F, size: SZ })] });
const gap = () => new Paragraph({ spacing: { ...DOUBLE, after: 0 }, children: [] });

const body = [
  new Paragraph({ heading: HeadingLevel.TITLE, alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "Timing Silver: Testing Safe-Haven, VIX and Neural-Network Hypotheses", bold: true, font: F, size: SZ })] }),
  H1("1. Introduction"),
  P("In this part we test whether silver (SLV) can be timed, that is, whether we can choose when to hold it and do better than just holding it. Many studies say gold is a \u201Csafe haven\u201D that does not fall when stocks fall, and some expect the same from silver. We test three hypotheses:"),
  B("**H1:** Silver acts like a safe haven, so the VIX (the market\u2019s \u201Cfear index\u201D) can tell us when to hold it."),
  B("**H2:** Neural networks using silver, gold and other market data can predict silver\u2019s direction."),
  B("**H3:** Adjusting the position size to volatility lowers risk without losing return."),
  H1("2. Data and Back-Testing Procedure"),
  P("We use daily Yahoo Finance prices from May 2007 to December 2023. Besides SLV, the data includes gold, copper, platinum, palladium and oil, miner ETFs (GDX, SIL), the US dollar, the VIX, the 10-year interest rate and the S&P 500. From these we build 53 inputs, such as past returns, moving averages and volatility."),
  P("The data is split by time, so the models never see the future (Table 1)."),
  caption("Table 1. Data periods"),
  table([["Period", "Dates", "Use"], ["Training", "2007\u20132016", "Models learn from this data"],
         ["Validation", "2017\u20132019", "We choose the best version of each strategy"],
         ["Test", "2020\u20132023", "We only report results"], ["Sealed", "2024 onward", "Never used; kept for one final test"]], [2000, 2000, 5360]),
  gap(),
  P("For the back-test, we compute each signal at the close and trade at the next day\u2019s open. Each trade costs 0.05% of the amount traded, and short positions pay an assumed fee of 0.5% a year."),
  P("The neural networks are re-trained every 3 months, using only past data."),
  P("We compare every strategy with buying and holding SLV. In total we tested 89 versions, counting earlier trial runs. They include networks using only silver data, silver plus gold, or silver plus stocks, the VIX, the dollar and oil, as well as the VIX rules and volatility sizing. For each method, we chose the version with the best result in the validation period (2017\u20132019) and only then looked at its 2020\u20132023 results. Finally, we checked whether the chosen strategies were significant at a strict level of 0.05 / 89 = 0.00056 (Bonferroni correction)."),
  H1("3. Strategies and Methodology"),
  H2("Safe-haven check and VIX rule (H1)"),
  P("We first measure how much silver and gold move with the S&P 500 on normal days and on the 5% worst stock-market days, using the method of Baur and Lucey (2010) on 2007\u20132019 data. Based on this, we test simple rules that use the VIX, the market\u2019s \u201Cfear index\u201D. The rule chosen on validation is: hold silver only when the VIX is high (above 23.2, the top 25% of past values), and stay in cash otherwise."),
  H2("Neural network (H2)"),
  P("The network looks at the last 60 days of data and predicts the probability that SLV will be higher in 5 days. If the probability is above 50% we buy silver; the higher it is, the bigger the position. We tried four network types (DLinear, NLinear, GRU, LSTM) and five input sets. The version chosen on validation is a GRU network, a type of network that remembers recent days, using all market data and buying only."),
  H2("Volatility sizing (H3)"),
  P("This method decides how much silver to hold, not whether to hold it. We forecast silver\u2019s volatility and reduce the position when volatility is high, aiming for a steady risk of 15% a year. The version chosen on validation applies this sizing to the neural network\u2019s buy signal, using the last 21 days of volatility as the forecast."),
  H1("4. Results"),
  P("All trading results are for the 2020\u20132023 test period, after costs."),
  H2("Safe-haven check and VIX rule"),
  P("Gold behaves like a safe haven, but silver does not. On the worst stock-market days, silver falls with stocks, while gold does not. Even so, the VIX rule did well: a Sharpe ratio of 0.42 against 0.35 for buy-and-hold, holding silver only 38% of the time. It works because silver tends to recover after fear peaks. However, the result is not significant (p = 0.22)."),
  H2("Neural network"),
  P("The network gave a Sharpe ratio of only 0.13 and earned 1.4% a year (p = 0.57). Its predictions were right only slightly more often than a coin flip (AUC 0.52, where 0.50 is random). Adding gold or other market data did not help in a consistent way."),
  H2("Volatility sizing"),
  P("Sizing clearly reduced risk. Yearly volatility fell from 32.7% to 14.6%, and the worst loss from 41% to 21%. The Sharpe ratio was 0.41, but the return was lower (6.0% a year) and the result is not significant (p = 0.27)."),
  caption("Table 2. Results of the selected strategies, 2020\u20132023, after costs"),
  table([["Strategy", "Return per year", "Std. dev. per year", "Sharpe", "Worst loss", "Time in silver"],
         ["Buy and hold SLV", "11.5%", "32.7%", "0.35", "-41.0%", "100%"],
         ["VIX rule", "10.5%", "24.7%", "0.42", "-33.8%", "38%"],
         ["Neural network (GRU)", "1.4%", "10.7%", "0.13", "-18.0%", "19%"],
         ["Network + volatility sizing", "6.0%", "14.7%", "0.41", "-20.6%", "38%"]], [2760, 1320, 1320, 1080, 1440, 1440]),
  gap(),
  H2("Comparison with the other models of the group"),
  P("We compared our results with the other models tested by the group, on the same period and with the same costs. The first-stage neural networks (MLP) had Sharpe ratios of \u20110.12 and 0.24, the HMM regime strategy \u20110.37, and the SLV/GLD pairs trade \u20110.31. Our VIX rule and volatility-sized network had the highest Sharpe ratios, but no strategy in the group beat buy-and-hold in a significant way."),
  H1("5. Conclusions and Limitations"),
  P("Silver is not a safe haven like gold, and neural networks could not predict its direction better than chance. The VIX rule and volatility sizing improved the Sharpe ratio and reduced losses, but these gains are not statistically significant. Volatility sizing is the most reliable tool, because it lowers risk whatever the signal."),
  P("Our work has some limitations:"),
  B("The test period is short (4 years) and dominated by a few events, such as the 2020 COVID crash."),
  B("We tested 89 versions, so good-looking results may come from luck."),
  B("We trade only one asset, and the fee for short positions is assumed."),
  B("Most of the articles behind our ideas could not be read in full because of access restrictions on the publishers\u2019 websites, so we tested their claims on our own data."),
];
const hstyle = { run: { font: F, size: SZ, bold: true, color: "000000" }, paragraph: { spacing: { ...DOUBLE, before: 0, after: 0 }, keepNext: true } };
const doc = new Document({
  styles: { default: { document: { run: { font: F, size: SZ } }, title: hstyle, heading1: hstyle,
            heading2: { run: { font: F, size: SZ, bold: true, italics: true, color: "000000" }, paragraph: { spacing: { ...DOUBLE, before: 0, after: 0 }, keepNext: true } } } },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] }] },
  sections: [{ properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } }, children: body }],
});
Packer.toBuffer(doc).then(b => fs.writeFileSync(process.argv[2], b));
