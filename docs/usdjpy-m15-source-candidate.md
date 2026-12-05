---
cursor:
  subagentId: "bc-7876cbac-4c91-55ac-bd63-821a7488e872"
---

# USD/JPY M15の公開仕様候補

2026-12-05（日本時間）に、公開ページだけを読んだ。問い合わせ、契約変更、データ取得、学習はしていない。既存のOANDA MT5保存分は技術確認用のままにしており、V1は変更していない。

候補は1件で、OANDA証券が公開しているREST API v20のUSD_JPYローソク足である。既存のMT5保存とは別の経路として見た。条件は揃っていない。短いUTC期間と取得手順は出していない。

## 読んだページ

- ローソク足の定義: https://developer.oanda.com/rest-live-v20/instrument-df/
- 取得パラメータ: https://developer.oanda.com/rest-live-v20/pricing-ep/
- 時刻と価格種別の型: https://developer.oanda.com/rest-live-v20/primitives-df/
- 英語の導入: https://developer.oanda.com/rest-live-v20/introduction/
- 日本の公開条件: https://www.oanda.jp/platform/api
- 日本の利用条件: https://help.oanda.jp/oanda/faq/show/720?site_domain=default
- トークン発行手順: https://help.oanda.jp/oanda/faq/show/1727
- デモ口座: https://help.oanda.jp/oanda/faq/show/226?site_domain=default

米国、カナダ、欧州のAPIライセンス本文は別法人の文書なので、OANDA証券の条件としては使っていない。

## 項目

| 項目 | 結果 | 読めた内容 | URL |
| --- | --- | --- | --- |
| UTCの足開始時刻 | 一部だけ確認 | `time` はローソク足の開始時刻。DateTimeはRFC3339の `Z` 形式、または1970-01-01 UTCからのUNIX秒。M15は「hour alignment」とだけ書かれ、その時の境界がUTCの0・15・30・45分かは書かれていない | https://developer.oanda.com/rest-live-v20/instrument-df/ と https://developer.oanda.com/rest-live-v20/primitives-df/ |
| 価格種別 | 選択名は確認、Midの式は未確認 | `price` の既定は `M`。`M` はmidpoint、`B` はbid、`A` はask。指定した側だけが返る。midpointの計算式は仕様にない | https://developer.oanda.com/rest-live-v20/pricing-ep/ と https://developer.oanda.com/rest-live-v20/primitives-df/ |
| 確定足 | 判別フラグは確認、不変であるかは未確認 | `complete` がtrueなのは、その足の終了時刻が未来でない場合。後から価格が変わらない、という意味は書かれていない | https://developer.oanda.com/rest-live-v20/instrument-df/ |
| 履歴範囲 | 未確認 | 英語の導入は「historical pricing information dating back to 2005」と書くが、USD_JPYやM15とは書いていない。日本のページは「履歴の上限 直近2週間・最大5,000レコード（それ以前は取得不可）」と書くが、ローソク足とは書いていない。1回の `count` の最大が5000であることは、ローソク足のパラメータとして書かれている | https://developer.oanda.com/rest-live-v20/introduction/ と https://www.oanda.jp/platform/api と https://developer.oanda.com/rest-live-v20/pricing-ep/ |
| ローカル保存と学習・バックテスト | 未確認 | 日本のFAQは、トークン発行画面のAPI契約書への同意を条件にしている。契約本文はログイン後の画面にあり、公開ページだけでは読めなかった。公開ページの「バックテストを推奨」は助言であり、保存や学習の許諾ではない | https://help.oanda.jp/oanda/faq/show/720?site_domain=default と https://help.oanda.jp/oanda/faq/show/1727 と https://www.oanda.jp/platform/api |
| 既存環境での取得可否 | 公開の前提は確認、この環境の充足は未確認 | 日本のRESTは、本番口座、Gold、プロコース、NYサーバーの1口座で25万円以上、トークン発行が公開条件。デモだけでは使えない。OSは「全て（オンライン）」。このWindows環境の口座が条件を満たすかは、ログインや問い合わせをしない限り未確認 | https://www.oanda.jp/platform/api と https://help.oanda.jp/oanda/faq/show/226?site_domain=default |

## 不足

CSV取込の短い期間を決める前に、次が公開資料から読めていない。

- M15の開始分がUTCの15分刻みであること
- Midの計算式
- `complete` が、後から変わらない確定足であること
- USD/JPYのM15として取得できる過去の長さ
- ローカル保存、学習、バックテストを許すOANDA証券の契約本文
- 今の口座が、公開されているRESTの利用条件を満たしていること

既存のMT5保存分はこの判断に使っていない。
