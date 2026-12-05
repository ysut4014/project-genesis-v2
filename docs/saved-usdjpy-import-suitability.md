---
cursor:
  subagentId: "bc-7876cbac-4c91-55ac-bd63-821a7488e872"
---

# 保存済みUSD/JPY M15の取込適合性

基準は Project Genesis V2 の保存済みCSV読込です。元ファイルは読んでおらず、書き換え、ダウンロード、学習、閾値変更、commit、push はしていません。V1 のファイルも変更していません。

根拠が5項目すべて揃う候補はなかったため、V2の `load_saved_usdjpy_m15` は呼んでいません。この関数は `price_type` に `bid`、`ask`、`mid` のいずれかを要求し、その値を系列名へ記録します。今回の保存記録は、保存された足の価格種別をそこまで証明していません。

## 確認した保存

`C:\Users\鈴木悠太\Desktop\ai-fx-trader-git\data\verification\mt5\usdjpy-m15` に、取得記録とSQLiteが2件ありました。同じ1日分はJSONとSQLiteがそれぞれ2パスに同じbytesで置かれています。`utc-20261019-20261024\20261024-110554-6037707` は空でした。4本だけの限定取得は、この保存場所には残っていません。

| 候補 | 宣言期間（UTC、終端を含まない） | 読めた本数 | 算術上のM15枠 |
| --- | --- | ---: | ---: |
| 5日 `20261026-203441-5027957` | 2026-10-19T00:00:00Z から 2026-10-24T00:00:00Z | 468 | 480 |
| 1日 `archive-20261024-112920-7939220` | 2026-10-20T00:00:00Z から 2026-10-21T00:00:00Z | 96 | 96 |

両方とも提供元は取得記録の `OANDA-Japan MT5 Demo`、環境 `DEMO`、銘柄 `USDJPY`、時間足 `M15`、package `5.0.6231`、terminal build `6272` です。SQLiteの `source` も同じサーバー名で、件数とUTC瞬間は対応するJSONと一致しました。時刻の文字はJSONが `+00:00`、SQLiteが `.000000Z` で、指す瞬間は同じです。

## 項目ごとの根拠

| 項目 | 記録 | 判定 |
| --- | --- | --- |
| 提供元 | `environment.server` が `OANDA-Japan MT5 Demo` | この限定保存の範囲では記録あり |
| 対象期間 | `rule` のUTC半開区間と `profile_id` | 記録あり |
| UTCの足開始 | `timestamp_kind=bar_open`。各行に `normalized_utc`。限定profileのraw秒と `-10800000ms` の対応は `APPROVED_FOR_REAL_DATA` | このprofileの中では記録あり。他期間へは広げていない |
| 開発検証に使える範囲 | `purpose` は `limited_real_bid_dataset_connection_and_persistence_verification`。`not_verified` は鮮度、セッション完全性、取引時間、独立した確定状態、バックテストまたは売買の価格基準、収益性 | 接続と保存の技術確認に限る、と記録あり。未見評価や学習の対象とは記録されていない |
| 価格種別 | 同じ接続での通常銘柄のchart modeを `BID` と観測。理由は `CURRENT_NORMAL_SYMBOL_CHART_MODE_BID`。`historical_generation_setting_proven` は `false`。`not_verified` に `price_basis_for_backtesting_or_trading` がある | 過去の足がbidで生成された根拠は揃っていない |

価格種別が揃わないため、どちらのファイルもV2の取込候補には選んでいません。

## 入力のSHA-256

| ファイル | bytes | SHA-256 |
| --- | ---: | --- |
| 5日 `acquisition.json` | 248038 | `9dd4b446eb2100b177e8303d3271da415c1389ffd858333a478968a96c61c6d7` |
| 5日 `dataset.sqlite3` | 139264 | `e4ffac5afc76fcff740e87b8a591260ea6cdb43e8eb3166c3037ef0aa766ee67` |
| 1日 `acquisition.json` と `limited-m15-day.json` | 54193 | `9c5522d7d12a9793be84c0a3ab560166a37f498a35cbac097243558150f64474` |
| 1日 `dataset.sqlite3` と `limited-m15-day.sqlite3` | 45056 | `16b62c4c2c7ca6d290870583605a7e4204ad0fffa0361189c7b911e6fec77c17` |

1日分の同名違いは、同じSHA-256なので同じbytesです。取得記録IDは5日が `mt5-acquisition-record-sha256-d43ca4915b42a0c2cddaa1e772aea72d4ba7860ec4a3584fef75067da47822ec`、1日が `mt5-acquisition-record-sha256-dee7edf1bbc092b2fcb2acecc833a3fdeb8c5bd2fa6d280ef88a469cba2a9ebe` です。

## 品質検査

SQLiteは `mode=ro` で開きました。5日は `market_prices` が468行、1日は96行で、JSONの `observed_count` と一致します。隣り合う足の間隔が15分でない箇所は、どちらも0件です。時刻はすべて15分刻みです。

5日の宣言窓に対する欠測は12本だけで、1区間にまとまっています。UTCの足開始は `2026-10-23T21:00:00Z` から `2026-10-23T23:45:00Z` までです。最初の足は宣言の開始と一致し、最後の実在足は `2026-10-23T20:45:00Z` です。1日の宣言窓に対する欠測は0本で、最初は `2026-10-20T00:00:00Z`、最後は `2026-10-20T23:45:00Z` です。

取得記録のcoverageとsession alignmentはどちらも `indeterminate` で、理由は `session_unavailable`（セッション予定がない）です。算術グリッドの記録も `does_not_prove_session_completeness=true` です。公式の取引休止時刻が記録にないため、5日の末尾12本を取引休止とも原因不明の内部欠損とも分けていません。内部の飛びはない、という観測と、宣言窓の終端側に未分類の12本がある、という観測だけを残します。1日は宣言窓の中に空きがありません。これはセッション完全性の証明ではありません。

基本OHLC品質の記録は両方 `PASSED` です。この検査はV2のCSV読込を通していないので、学習・検証・テストの推論窓数と評価対象件数は出していません。
