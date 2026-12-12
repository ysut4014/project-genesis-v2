# Project Genesis V2 — 人工M15／単方向GRUの初期実験

独立した新規プロジェクトです。V1のファイル・モデル・取得器・特徴量実装を読み込まず、新規の人工データ生成とPyTorchコードだけで動作します。V1納品ZIPは変更しません。実データ取得、MT5、口座設定、発注機能はありません。保存済みのUSD/JPY M15 CSVをローカルから読む経路は、取得ではなく品質検査までです。

## 今回の仮説と責任範囲

| 項目 | 初期実験の定義 |
| --- | --- |
| データ | 2001-02-01 UTCから576本の人工M15。価格は任意単位の決定的な波形で、実相場ではない |
| 分割 | 時刻で学習・検証・テスト各192本に分割した後、それぞれの区間内だけでウィンドウ生成 |
| 入力 | `open, high, low, close`の順。確定した過去32本、形状`batch × 32 × 4` |
| 予測時点 | 基準足の開始時刻+15分に、その足の確定OHLCを利用できるという人工仮定 |
| ラベル | `close(t+16)/close(t)-1 > 0`を1、それ以外を0。予測時点から16本後の足の確定までが4時間 |
| モデル | PyTorch `nn.GRU`、単方向・1層・隠れ次元32・dropout 0、最終状態から1 logit |
| 学習 | CPU／float32、8 epochs、batch 32、Adam、学習率0.003、seed 20261205。学習区間だけをfit |
| 推論 | sigmoid確率0.5以上をクラス1とする人工ルール。ウィンドウごとに隠れ状態を初期化し、ラベルは渡さない |
| 保存 | `state_dict`とJSONメタデータ。標準化器・特徴量列順・仮説・学習範囲・PyTorch版・重みSHA-256を記録 |

入力32本・隠れ次元32・4時間先・二値化・閾値0.5は初期仮説です。実データや実運用への採用、予測性能の合格基準ではありません。検証・テスト結果を使った設定変更やモデル選択は行いません。

標準化の平均・母標準偏差は学習区間の有効OHLC行だけから計算し、検証・テスト・推論では更新しません。観測値が一定の列のscaleは1とします。これは欠損の0埋めとは異なります。

## Windows／Python 3.11で実行

64-bit Python 3.11と`py`ランチャー、依存取得用のインターネット接続が必要です。Git・V1・MT5・認証情報は不要です。PowerShellでこのREADMEのあるフォルダから実行します。venvのactivateや実行ポリシー変更は不要です。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m project_genesis_v2 --output-directory artifacts\gru-demo
$LASTEXITCODE
.\.venv\Scripts\python.exe -m pytest -q
```

CPU版PyTorch 2.15.0+cpu・NumPy 2.4.6、試験用pytest 9.2.0を固定しています。`requirements-dev.txt`はpytestと画面の検証用依存を含みます。上記の順序でランタイムを先に導入してください。依存配布先への接続失敗やDLL読込失敗があれば、その出力を保持して停止します。

出力先は**未作成の新規ディレクトリ**を指定します。既存の空フォルダや部分成果物も上書きしません。再実行時は`artifacts\gru-demo-2`など別名を使ってください。学習途中で失敗した場合も部分成果物を残します。

| 出力 | 内容 |
| --- | --- |
| `artificial-m15.json` | 生成した人工OHLCとUTC足開始時刻 |
| `model/weights.pt` | PyTorch標準の重みstate_dict。optimizerや学習オブジェクトのpickleは保存しない |
| `model/metadata.json` | 単方向構造、特徴量列順、仮説、学習専用標準化器、学習件数・loss、版とhash |
| `predictions.json` | 各区間の全有効入力窓に対する時刻・確率・分類。末尾のラベル未取得窓も含む |
| `report.json` | 区間別採用／除外件数、理由、3方式の共通評価時刻・正解ラベル・予測クラスと集計、保存前後の一致確認 |

```powershell
Get-Content artifacts\gru-demo\report.json -Raw
```

連続した標準入力では各区間192本から入力窓161件、ラベル付き145件になります。最初31本は入力履歴不足、最後16窓は将来ラベルが同一区間内にないためです。その16窓も推論対象からは除外しません。混同行列は行が正解クラス、列が予測クラスです。学習区間の集計はin-sampleの学習診断で、未見予測ではありません。精度に合格ラインはありません。

## 閲覧専用ダッシュボード

上記のセットアップ後、リポジトリのルートで人工データを生成し、その出力を指定してStreamlitを起動します。`requirements-dev.txt`をインストール済みなら、最初のコマンドは省略できます。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
.\.venv\Scripts\python.exe -m project_genesis_v2 --output-directory artifacts\gru-dashboard-demo
if ($LASTEXITCODE -ne 0) { throw "人工デモの生成に失敗しました。" }
.\.venv\Scripts\python.exe -m streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8512 --server.headless true --server.fileWatcherType none --browser.gatherUsageStats false -- --run-directory artifacts\gru-dashboard-demo
```

起動したら、ブラウザーで [http://127.0.0.1:8512](http://127.0.0.1:8512) を開きます。終了するには、起動したPowerShellで `Ctrl+C` を押します。ポートが使用中なら `--server.port` とURLのポート番号を合わせて変更してください。出力先がすでにある場合は、未作成の名前を `--output-directory` と `--run-directory` の両方に指定します。画面上のフォルダー欄でも切り替えられます。相対パスはリポジトリのルートが基準です。

最初に **A・ダッシュボード** が開きます。「対象区間」で学習・検証・テストを切り替えます。標準の人工データでは、各区間の**分類評価は145件**で、正解ラベルがある時刻を集計します。**損益判断は161件**で、正解ラベルがない末尾16件も、判断時点で入力が揃っていれば含めます。損益判断の件数は約定件数とは別です。

画面上部の **B・稼働状況** では、固定サンプルの運用状態、資金状況、保有ポジション、異常履歴を確認できます。「デモ表示」の画面で、MT5への接続や発注は行いません。Aに戻ると、選んでいた区間と出力フォルダーが保持されます。

画面上部の **C・データ品質** は、`inspect-saved-csv` が書いた検査JSONを表示します。同じ画面の **オフライン損益比較** は、`backtest-saved-csv` が書いたJSONを、検査JSONと照合してから表示します。この画面はCSVを読み直さず、学習、損益計算、発注も行いません。欠損のない標準576本では、学習・検証・テストの各区間が**推論窓161件**、**分類の評価対象145件**です。価格が空欄の行、欠測したM15、欠損件数は0です。

次の例は、人工の576本をCSVにして検査し、結果をUTF-8のJSONへ保存してからCで開きます。実データの取得はしません。検査の終了コードを確認し、成功したときだけ `Set-Content -Encoding utf8` で保存します。同じパスのJSONがある場合、成功したときだけ上書きします。Windows PowerShell の `>` はUTF-16になるため使いません。2つのUTC時刻は、2001-02-01 00:00 UTCから連続する576本で、193本目（bars[192]）と385本目（bars[384]）の開始です。

```powershell
New-Item -ItemType Directory -Force artifacts | Out-Null
.\.venv\Scripts\python.exe -c @'
import csv
from pathlib import Path
from project_genesis_v2.data import artificial_m15
path = Path('artifacts/artificial-usdjpy-m15.csv')
with path.open('w', encoding='utf-8', newline='') as handle:
    writer = csv.writer(handle)
    writer.writerow(['timestamp', 'open', 'high', 'low', 'close'])
    for bar in artificial_m15():
        stamp = bar.timestamp.strftime('%Y-%m-%dT%H:%M:%SZ')
        writer.writerow([stamp, bar.open, bar.high, bar.low, bar.close])
print(path.resolve())
'@
if ($LASTEXITCODE -ne 0) { throw "人工CSVの作成に失敗しました。" }
$inspection = .\.venv\Scripts\python.exe -m project_genesis_v2 inspect-saved-csv --csv artifacts\artificial-usdjpy-m15.csv --price-type bid --source artificial_m15 --validation-start 2001-02-03T00:00:00Z --test-start 2001-02-05T00:00:00Z
if ($LASTEXITCODE -ne 0) { throw "保存済みCSVの検査に失敗しました。" }
Set-Content -Path artifacts\quality-inspect.json -Value $inspection -Encoding utf8
```

上のStreamlitを起動し、ブラウザーで画面を開いたまま、上部の **C・データ品質** を選びます。「検査JSON」に `artifacts\quality-inspect.json` と入力して Enter を押します。相対パスはリポジトリのルートが基準です。出所は `artificial_m15`、価格種別は `bid` です。価格が空欄の行、欠測したM15、欠損件数は0で、区間の表は学習・検証・テストとも推論窓161件、分類の評価対象145件です。

- **モデル比較**：選択した学習／検証／テスト区間で、GRU・学習多数派・1本モメンタムの評価件数・正解率・正解／予測それぞれのクラス別件数・混同行列を表示します。比較結果のない旧JSONは基準モデルを「未評価」とし、値を補いません。
- **時系列**：人工終値とGRUスコアを、基準足の開始＋15分という確定仮定時刻で同じUTC軸へ対応付けます。ツールチップには足開始UTCも残します。ウォームアップ31本のスコアは空白のままです。欠測・時刻欠落で線を切り、補間・0埋めはしません。区間末尾のラベルなし16件も推論スコアは表示します。
- **検証条件**：人工データ区分、モデル実装版・PyTorch版・重みhash、3区間のUTC範囲、入力窓32本・隠れ次元32・4時間先16本、推論件数とラベル付き評価件数を表示します。仮説や運用許可の状態は変更しません。

Aは保存済み`report.json`・`artificial-m15.json`・`predictions.json`・`model/metadata.json`を読みます。学習・再推論・モデル重みの読込・成果物の書換えは行いません。CLIの`report.json`へ追加した`format_version=1`、`model_version`、重みhashと3つのJSONのSHA-256で内容の対応を確認します。hashは内容照合であり、実行の一意性や真正性の証明ではありません。画面は`weights.pt`自体のhashを再計算しません。

| 画面のエラー | 確認する箇所 |
| --- | --- |
| `missing_file` | 指定フォルダーに上記4 JSONが揃っているか。デモの途中終了やフォルダー指定を確認 |
| `invalid_json` | 表示されたファイルがUTF-8のJSONとして読めるか。壊れた成果物を画面で修復しない |
| `format_mismatch` | 版・項目型・UTC時刻・件数の不一致。旧版の未version化レポートは現在のCLIで**別の新規フォルダー**へ生成する |
| `artifact_mismatch` | 別の出力セットのJSONを混ぜていないか、生成後の変更がないか |
| `read_error` | 表示されたファイルの読取権限など。昇格や自動再試行は行わない |

エラー時は理由を表示して結果の描画を止めます。最後に正常表示した値を現在の結果として残しません。画面を開くだけでデモを再実行することはありません。

GitHub Actionsでは、`main` 向けのプルリクエストと `main` へのpushで、[Windows／Python 3.11のワークフロー](.github/workflows/pytest.yml)が `python -m pytest -q` を実行します。

## 人工M15の3方式比較

比較は既存のラベル付き入力窓を共通の評価対象にします。テスト区間では3方式とも**同じUTC時刻・同じ正解ラベルの145件**です。GRUの推論161件とは区別し、末尾のラベルなし16件を評価へ追加しません。学習・検証区間もそれぞれ同じ方式で比較します。基準が入力32本より少ない履歴で計算できても、評価対象時刻を広げません。

| 方式 | 固定ルール |
| --- | --- |
| GRU | 既存の学習条件を維持。上昇確率が0.5以上なら1、それ以外は0 |
| 学習多数派 | **学習区間のラベル付き145件だけ**から多数派を決定し、全区間で同じクラスを固定予測。同数ならクラス0。検証・テストの分布は選択に使わない |
| 1本モメンタム | 基準足と直前の連続確定足で`close(t)/close(t-1)-1 > 0`なら1。**リターン0と負値はクラス0**。未来ラベル・将来価格を予測入力へ渡さない |

これらは人工比較の固定ルールで、運用閾値の承認や実市場での優劣の主張ではありません。GRUのfit対象・seed・epochs・モデル構造・分類閾値は変更していません。

`report.json`の既存GRU集計を保持し、`model_comparison`を追加しています。

- `majority`：fit区間、学習ラベルのクラス別件数、固定予測クラス、同数時クラス。
- `partitions[].samples`：1行に共通の`anchor`（足開始UTC）、`available_at`（開始＋15分）、`true_class`、3方式の`predicted_classes`を保持します。方式ごとに別の対象時刻や正解ラベルを選びません。
- `partitions[].models`：`evaluation_count`、正解の`class_counts`、予測の`predicted_class_counts`、`accuracy`、行＝正解／列＝予測の`confusion_matrix_true_by_predicted`。各クラス配列の順は`[0, 1]`です。

画面は比較時刻・ラベル・固定ルール・集計と元JSONの対応を検査し、不一致なら描画を止めます。旧JSONに比較結果がなければその場で基準を実行せず、未評価を維持します。比較JSONは既存の`format_version=1`への追加項目であり、既存の生成物は上書きしません。

比較を新しく生成する場合は、未作成の出力先を指定します。

```powershell
.\.venv\Scripts\python.exe -m project_genesis_v2 --output-directory artifacts\gru-comparison-demo
$LASTEXITCODE
.\.venv\Scripts\python.exe -m streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8512 --server.headless true --server.fileWatcherType none --browser.gatherUsageStats false -- --run-directory artifacts\gru-comparison-demo
```

すでにこの出力先がある場合は、表示コマンドだけを実行するか、新規生成には別名を指定してください。全方式で正解ラベルのない16件を埋めず、人工データ上の精度・順位に合格ラインを設けません。

## 人工M15のオフライン損益

分類のあと、同じ人工系列で約定だけを模擬します。実データの取得、再学習、閾値の変更、実発注はしません。次のルールは結果を見る前に固定し、損益を見て変えません。

| 項目 | 固定した内容 |
| --- | --- |
| 方向 | 買いのみ、同時に最大1ポジション。クラス1は買い候補、クラス0は見送り。売りにはしない。保有中のクラス1は足さない |
| 判断 | 確定した基準足までの入力窓だけを使う。クラスは既存のGRU閾値0.5、学習多数派、1本モメンタム。判断時刻は、その入力窓が確定し、基準足が区間の開始以上かつ終端未満であるもの。終端は分割時に決めた時刻。将来の価格欠損とラベルの有無では増減しない |
| 新規約定 | 基準足の次に連続する足の始値。同じ足では約定しない。次の足が無い、15分より離れている、またはそのOHLCが欠損・不正なら約定せず、さらに後の足へ飛ばさない |
| 決済時刻 | 新規約定した足の開始から16本、つまり4時間後の足の始値。その足が同じ区間にあり、途中の15分時刻がすべてあり、決済足のOHLCが有効なときだけ約定する。クラス0では手仕舞いしない |
| 欠損と期末 | 上の条件を満たさない保有は未決済のまま残す。評価期間の終わりに残った保有も決済せず、未決済件数に数える。実現損益には入れない |
| 数量と費用 | 数量は人工価格の1単位。スプレッド0.02は往復で負担し、入りは始値に0.01を足し、出は始値から0.01を引く。スリッページは約定ごとに不利方向へ0.005。手数料は約定ごとに0.01。単位はいずれも人工価格 |
| 実現損益 | 決済済みだけを合計する。控除前は決済の始値から新規の始値を引いた値。控除後は、決済1件につき0.02+0.005×2+0.01×2=0.05をさらに引く |
| 取引なし | 同じ判断時刻で常に見送りとする。約定0、未決済0、実現損益0 |

学習区間の損益は見ている系列の中での計算です。人工価格の差であり、実市場の損益ではありません。

比較する4方式は、GRU、学習多数派、1本モメンタム、取引なしです。判断時刻と費用は4方式で同じです。当初の145件はラベルが作れた時刻だったため、将来の欠損とラベルの有無が対象を変えていました。その結果は残し、上の行へ直したあとの基準系列を計算し直しています。両方の件数と実現損益は `docs/offline-pnl-simulation.md` にあります。方向、保有、決済、費用、閾値、モデルは変えていません。損益シミュレーションを追加したあとの全試験は、既存110件を含めて **118 passed、失敗・error・skip各0、終了コード0**（45.56秒）です。追加8件は先回り約定の禁止、欠損をまたぐ新規約定の禁止、手計算との費用一致です。再学習、閾値変更、実発注、実データの取得はしていません。過去の110件へはこの118件を加算しません。判断時刻を確定入力と区間終端だけにしたあとの全試験は、既存118件を含めて **122 passed、失敗・error・skip各0、終了コード0**（44.24秒）です。追加4件は、将来欠損とラベル不足が判断時刻を変えないこと、入力窓の欠損は判断から外れること、切替系列と未見系列でも再学習しないことです。過去の118件へはこの122件を加算しません。将来の足の削除・価格変更が、それより前の判断時刻と買い候補を変えないことの回帰を足した全試験は、既存122件を含めて **123 passed、失敗・error・skip各0、終了コード0**（55.44秒）です。過去の122件へはこの123件を加算しません。

## 欠損と境界、読戻しの契約

- 時刻はUTCのM15足開始。重複・逆順・系列混在は拒否し、並べ替えません。
- 入力32本に時刻欠落や不正／欠損OHLC、未確定足があれば、その入力窓を除外します。補間や0埋めはしません。
- ラベルまでの16本にも連続性・有効値を要求します。欠損をまたいだ位置指定や、隣の区間の価格で4時間先を補いません。
- 区間開始の不足履歴を前区間から借りません。学習・検証・テストの`input_exclusions`と`label_exclusions`を別に数えます。
- `load_model()`と`predict()`にはfitやラベル読取がありません。特徴量順や構造・学習scopeの不一致、重みhash不一致等は拒否します。
- 読戻しは同じPyTorch版・CPUで、自分で作成したローカル成果物を対象にします。重みhashはbytesの照合で、メタデータの真正性や第三者ファイルの安全性を証明しません。

## 保存済みUSD/JPY・M15 CSV

手元のCSVをオフラインで読み、時系列分割と評価対象件数の確認までを行います。ダウンロード、MT5、行の並べ替え、補間、モデルの再学習、閾値の変更はしません。`source`は出所の記録であり、接続先には使いません。

必須列はこの順だけです。列の過不足、列名の違い、ヘッダなしは拒否します。

```text
timestamp,open,high,low,close
```

| 項目 | 定義 |
| --- | --- |
| `timestamp` | 足の開始時刻。`Z`または`+00:00`付きのISO-8601。日付と時刻の区切りは`T`でも空白でも同じ瞬間。タイムゾーンなし、UTC以外のオフセット、15分刻みでない分、0でない秒・マイクロ秒は拒否し、UTCへずらして採用しない |
| `open,high,low,close` | 空欄だけを欠損とする。0にはしない。文字、非有限値、0以下、四本が揃ったときの`low <= min(open, close) <= max(open, close) <= high`の不成立は不正OHLCとしてファイル全体を拒否する |
| 行順 | ファイルに書かれた順がUTCの昇順でなければならない。重複と逆順は拒否し、並べ替えも後勝ちもしない |
| 欠測スロット | 隣り合う行の間に無いM15開始UTCを記録する。行は補わない |

価格種別と取得元はCSVの列ではありません。読込引数で記録します。

| 記録 | 内容 |
| --- | --- |
| `price_type` | `bid`、`ask`、`mid`のいずれか。系列名は`USDJPY_M15_BID`のように、種別を大文字で足す |
| `source` | 前後の空白を除いた空でない文字列。保存ファイルの出所ラベル |
| `instrument` / `timeframe` | この経路では常に`USDJPY`と`M15` |

空欄の価格は、その足開始UTCと列名を`missing_fields`へ記録し、`complete=False`の行として残します。欠損価格を含む32本、または欠測スロットをまたぐ32本は、既存の`invalid_or_missing_input`または`input_gap`として入力窓から除きます。4時間先までの16本に欠損価格または欠測がある窓は、入力窓に残っていても`invalid_or_missing_target_path`または`future_gap`として評価対象から除きます。評価対象件数は区間ごとの`evaluation_count`です。

576本以上のファイルで、既存の人工実験と同じ192本区切りを使う例です。短いファイルでは、その範囲内のUTC M15開始を境界に指定します。

```python
from project_genesis_v2.saved_csv import inspect_saved_m15, load_saved_usdjpy_m15

saved = load_saved_usdjpy_m15("local-usdjpy-m15.csv", price_type="bid", source="local_file")
report = inspect_saved_m15(
    saved,
    validation_start=saved.bars[192].timestamp,
    test_start=saved.bars[384].timestamp,
)
```

同じ検査は、次の1コマンドでも実行できます。人工デモは、これまでどおり `python -m project_genesis_v2 --output-directory` です。この検査は保存済みCSVの読込と件数の確認までで、実データの取得、学習、損益計算、発注はしません。

```powershell
.\.venv\Scripts\python.exe -m project_genesis_v2 inspect-saved-csv --csv local-usdjpy-m15.csv --price-type bid --source local_file --validation-start 2001-02-03T00:00:00Z --test-start 2001-02-05T00:00:00Z
$LASTEXITCODE
```

`--price-type` は `bid`、`ask`、`mid` です。`--source` は出所のラベルです。`--validation-start` と `--test-start` は検証区間とテスト区間の開始UTCで、15分足の開始時刻だけを受けます。上の2時刻は、2001-02-01 00:00 UTCから連続する576本で、193本目（bars[192]）と385本目（bars[384]）の開始です。別のファイルでは、その範囲内のUTCを指定します。

成功時の標準出力は1個のJSONです。`missing_field_count` は価格が空欄の行数、`absent_slot_count` は行と行の間に無いM15の数、`missing_count` はその合計です。`csv_sha256` は、検査で読んだCSVファイルの生バイト列のSHA-256です。`partitions` の各区間は `inference_windows`（推論窓数）と `evaluation_count`（分類の評価対象件数）を持ちます。列の過不足、不正なOHLC、UTCのM15でない時刻、重複、逆順は、理由を標準エラーのJSON `error` に書き、終了コード1で停止します。

検査JSONに記録されたバイト列と、いまのCSVファイルが同じかは次のコマンドで照合します。CSVは価格として読み直さず、ファイルの生バイト列のSHA-256を `csv_sha256` と比べます。確認できるのは、検査したときのCSVと今のファイルのバイト一致です。価格の再計算、欠損の再集計、学習、損益計算、発注はしません。

```powershell
.\.venv\Scripts\python.exe -m project_genesis_v2 verify-saved-csv --csv artifacts\artificial-usdjpy-m15.csv --report artifacts\quality-inspect.json
$LASTEXITCODE
```

終了コード0のとき、標準出力は一致した `csv_sha256` を含むJSONが1個です。終了コード1のとき、標準エラーのJSON `error` が理由です。`csv_sha256_mismatch` はバイト列が違うとき、`csv_sha256_unrecorded` は項目がない過去の検査JSON、`csv_sha256_invalid` は記録されたハッシュの形式が違うとき、`invalid_json` は壊れたJSON、`csv_file_required` と `report_file_required` はファイルがないときです。

検査JSONの `csv_sha256` と今のCSVが一致したときだけ、同じバイト列を価格として読み、学習多数派・1本モメンタム・取引なしのオフライン損益を比較します。価格種別、検証開始UTC、テスト開始UTCは検査JSONの値を使います。学習多数派は学習区間のラベルだけから求め、3方式は同じ判断時刻、買いのみ・最大1ポジション・16本保有、同じ費用でシミュレーションします。実データの取得、GRUの学習、発注はしません。バイト列が違うとき、改行だけの変更を含めて、損益は計算せず終了コード1で止まります。

```powershell
.\.venv\Scripts\python.exe -m project_genesis_v2 backtest-saved-csv --csv artifacts\artificial-usdjpy-m15.csv --report artifacts\quality-inspect.json
$LASTEXITCODE
```

終了コード0のとき、標準出力はJSONが1個です。`costs` が適用した費用です。`partitions` の各区間は、方式ごとに `decision_count`（判断件数）、`entry_fills`（取引件数）、`realized_pnl_after_costs`（費用控除後の実現損益）、`unsettled_count`（未決済件数）を持ちます。`majority.fit_partition` は `train` です。終了コード1のとき、標準出力は空で、標準エラーのJSON `error` が理由です。ハッシュ不一致は `csv_sha256_mismatch` です。

損益JSONは、検査と同じく終了コード0のときだけUTF-8で保存します。

```powershell
$backtest = .\.venv\Scripts\python.exe -m project_genesis_v2 backtest-saved-csv --csv artifacts\artificial-usdjpy-m15.csv --report artifacts\quality-inspect.json
if ($LASTEXITCODE -ne 0) { throw "保存済みCSVの損益評価に失敗しました。" }
Set-Content -Path artifacts\quality-backtest.json -Value $backtest -Encoding utf8
```

C・データ品質で、検査JSONに `artifacts\quality-inspect.json`、バックテストJSONに `artifacts\quality-backtest.json` を指定します。SHA-256と検証・テストの開始UTCが一致すると、**オフライン損益比較** に費用条件、CSVのSHA-256、学習多数派・1本モメンタム・取引なしの判断件数、取引件数、費用控除後の実現損益、未決済件数が出ます。「損益の区間」で学習・検証・テストを切り替えます。ハッシュか区間境界が違うときは理由を表示し、その損益を同じCSVの結果としては出しません。バックテストJSONを空にすると、検査JSONの品質表示だけが残ります。



## スマホ向けデモ検証モニター

監視画面は別のStreamlit入口です。保存済みの人工デモのテスト区間を時系列に再生し、GRUの費用控除後の累積実現損益、再生本数、決済件数、最終更新時刻（JST）、更新停止や異常を表示します。価格と損益は人工単位です。MT5口座の現在の損益や実相場での検証結果は対象外です。

上記のセットアップ後、PowerShellで人工デモを生成します。

```powershell
.\.venv\Scripts\python.exe -m project_genesis_v2 --output-directory artifacts\gru-phone-source
```

別のPowerShellで、プロジェクトのルートから監視画面を起動し、http://127.0.0.1:8513 を開きます。

```powershell
.\.venv\Scripts\python.exe -m streamlit run monitor.py --server.address 127.0.0.1 --server.port 8513 --server.headless true --browser.gatherUsageStats false -- --monitor-directory artifacts\phone-monitor
```

元のPowerShellで再生を開始します。既定では2秒ごとに4本ずつ進み、決済時点に到達した取引だけを累積損益に反映します。画面を開いている間は2秒ごとに監視ファイルを再読込します。

```powershell
.\.venv\Scripts\python.exe -m project_genesis_v2.demo_monitor --run-directory artifacts\gru-phone-source --output-directory artifacts\phone-monitor
```

再実行時は新しい監視出力フォルダーを指定し、画面の `--monitor-directory` も同じパスに変えます。再生が完了すると、画面には最終結果が残ります。外出先で閲覧する場合は、起動PCを稼働させ、別途用意した認証付きのアクセス経路から、この監視画面に接続します。

### MT5デモ口座の実相場を表示する

WindowsのMT5デモ端末が配信するUSD/JPYのM15終値を、監視画面で確認できます。取得には `MetaTrader5` を入れたPython環境と、ログイン済みのデモ端末が必要です。銘柄名は端末に表示される接尾辞も含めます（例 `USDJPY-`）。指定した口座・サーバー・デモ種別は、読取の前後で照合します。

#### Windowsの初回セットアップと起動

V2一式を任意のフォルダーに展開し、`monitor.py` と `Start-GenesisMonitor.ps1` が同じフォルダーにあることを確認します。64ビット版Python 3.11と、デモ口座でログイン済みのMT5端末を使用します。PowerShellで展開したフォルダーに移動し、初回だけ以下を実行します。別ドライブに移す場合も、移動先で仮想環境を作り直します。

```powershell
& {
    py -3.11 -m venv .venv
    if ($LASTEXITCODE -ne 0) { return }

    $python = ".\.venv\Scripts\python.exe"
    & $python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { return }
    & $python -m pip install --no-deps -e .
    if ($LASTEXITCODE -ne 0) { return }
    & $python -m pip install -r requirements-dashboard.txt MetaTrader5
    if ($LASTEXITCODE -ne 0) { return }
    & $python -c "import MetaTrader5, streamlit; print('Setup OK')"
}
```

`Setup OK` が出たら、同じフォルダーで次を実行してデモ口座番号を入力します。以下は起動確認用の3回取得です。配布元を確認したファイルのダウンロード時のブロックを解除してから起動します。

```powershell
Unblock-File -LiteralPath .\Start-GenesisMonitor.ps1
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\Start-GenesisMonitor.ps1 -Samples 3
```

スクリプトは外為ファイネストのデモサーバーと `USDJPY-` を使います。MT5端末のインストール先が既定と異なる場合は、`-TerminalPath` で `terminal64.exe` のフルパスを渡します。他のデモサーバーや銘柄は下の手動起動手順を使います。

起動スクリプトは本体と同じフォルダーの `.venv` を使い、`artifacts` 配下に実行ごとの出力先を割り当てます。取得と監視画面は同じ出力先を使い、建玉も読み取ります。`-Samples` を省略すると、15秒間隔で121回（約30分）取得します。

PCでは [監視画面](http://127.0.0.1:8513/) を開き、最終取得時刻が進むことを確認します。取得が正常に終わると、PowerShellに `取得終了コード 0` が出ます。8513番を前回の監視画面が使っている場合は、その起動ウィンドウで `Ctrl+C` を押してから再実行します。

スマートフォンから見る場合は、起動PCを稼働させます。Tailscale Serveを使用する構成では、PCの8513番ポートを配信先に設定し、同じtailnetに接続した端末から配信URLを開きます。

#### 監視画面と取得を手動で起動する

監視画面を起動済みの場合はそのターミナルで Ctrl+C を押し、同じ8513番ポートに相場監視モードで起動し直します。Tailscale Serveを同じポートに向けている場合は、同じスマホURLで開けます。

```powershell
.\.venv\Scripts\python.exe -m streamlit run monitor.py --server.address 127.0.0.1 --server.port 8513 --server.headless true --browser.gatherUsageStats false -- --market-directory artifacts\mt5-phone-market
```

別のPowerShellで、プロジェクトのルートから読み取りを開始します。

```powershell
$terminal = (Read-Host "terminal64.exe のフルパス").Trim('"')
$demo = Read-Host "デモ口座番号"
$server = Read-Host "デモサーバー名"
$symbol = Read-Host "MT5のUSD/JPY銘柄名"
.\.venv\Scripts\python.exe -m project_genesis_v2.market_monitor --terminal $terminal --login $demo --server $server --symbol $symbol --output-directory artifacts\mt5-phone-market
```

初期設定は15秒間隔で最大20回、各回で端末の0番足を除いた最大64本を読み取ります。画面の「最終取得処理」はPCの時刻（JST）です。「最新足の変化を観測」は監視開始後に最新足の変化を観測した時刻で、最初の取得時も含みます。横軸は取得した足の順番です。ブローカーの足時刻をUTCやJSTとして表示するには、その時刻規則の照合が別途必要です。[MT5の足取得仕様](https://www.mql5.com/en/docs/python_metatrader5/mt5copyratesfrompos_py)

取得に失敗した回は価格の代わりにエラーを表示します。読み取り回数に達した場合は、取得を終了したことと最後の価格を表示します。再実行時は両コマンドで同じ新しい監視出力フォルダーを指定します。この画面は価格の読み取り専用です。

#### デモ口座の保有ポジションを表示する

相場の読み取りコマンドに `--include-positions` を加え、監視画面と取得処理に同じ新しい出力フォルダーを指定します。画面には口座全体の件数、銘柄ごとのBUY・SELL別ロット、MT5の建玉損益を合計した金額（口座通貨、スワップ別）、チケットごとの建値と現在価格を表示します。[MT5の建玉取得仕様](https://www.mql5.com/en/docs/python_metatrader5/mt5positionsget_py)

取得できた建玉が空なら0件、取得に失敗したらエラーを表示します。このオプションの出力にはチケット番号・建玉数量・損益が含まれます。監視画面はアクセスを許可した端末から閲覧してください。

## MT5デモ口座の読み取り診断

WindowsでMT5端末を開き、既存のデモ建玉1件を対象に、建玉・注文・約定履歴と接続状態を確認します。事前に同じPython環境へ `MetaTrader5` を導入してください。MT5なしで使う既存の検証コマンドに、この依存は不要です。

```powershell
$terminal = Read-Host "terminal64.exe のフルパス"
$demo = Read-Host "デモ口座番号"
$server = Read-Host "デモサーバー名"
$symbol = Read-Host "MT5の銘柄名"
$positionId = Read-Host "建玉識別子（POSITION_IDENTIFIER）"
.\.venv\Scripts\python.exe -m project_genesis_v2 inspect-mt5-demo --terminal $terminal --login $demo --server $server --symbol $symbol --position-id $positionId --samples 3 --interval 2
```

建玉識別子は `positions_get()` の `identifier`、または注文・約定履歴の `position_id` です。全決済済みの建玉も指定できます。出力は各回の数量、件数、接続状態とエラーのJSONです。失敗した回は以前の数量を持ち越さず、観測中に1回でもエラーがあれば終了コード1を返します。口座番号・建玉識別子・チケット番号は出力しません。

`volume_match` は通常の新規・決済の約定数量と建玉の残数量が一致するかを示します。履歴が空、判定の対象外となる約定がある、または観測中の情報が不整合な場合は `null` です。接続状態は取得時点で端末が報告した値です。診断は読み取り専用です。

### 決済要求のオフライン照合

`project_genesis_v2.close_reconciliation.reconcile_close()` は、新規発注を停止した状態で保有分の全数量に対して出した決済要求を、呼び出し側が用意した照合データから判定します。口座・建玉・決済要求・注文の識別子を一致させ、約定数量と残数量はロット刻みの整数単位で比較します。

履歴を取得できない、注文を特定できない、履歴が古い、元の注文が処理中、または数量に矛盾がある場合は `hold` です。全決済の確認は `closed` です。元の注文が終了し、決済されずに残った数量が確認できた場合は、その数量を `retry_candidate` として返します。

この関数は模擬入力で検証する判定部です。MT5診断JSONの集計値から確定情報を推測せず、再発注・新規発注・運用再開も行いません。

#### 注文番号が未記録の決済を手動で照合する

送信後に停止して注文番号が残らなかった場合は、新規発注と決済要求の再送を止めた状態で、次の順に記録を突き合わせます。

1. ローカルの決済要求記録から、口座とサーバー、建玉識別子、要求ID、銘柄、決済方向、要求数量、送信時刻を確認します。時刻は同じ基準にそろえて比較します。
2. 送信応答の控えやブローカーが確認した取引記録など、元の要求と注文番号を直接結び付ける記録を確認します。MT5の `request_id` は端末が付けた識別子です。銘柄、時刻、方向、数量は候補を絞る手掛かりとして使い、元の要求との対応を記録で確認できるまで保留します。[MT5の送信結果](https://www.mql5.com/en/docs/constants/structures/mqltraderesult)
3. 同じ口座で、建玉識別子を軸に有効注文、注文履歴、約定履歴、最新の建玉を確認します。決済約定は注文番号と建玉識別子の両方で照合します。元の注文が終了し、決済約定数量と最新の残数量の合計が要求数量に一致することを、銘柄のロット刻みにそろえて確認します。[注文履歴](https://www.mql5.com/en/docs/python_metatrader5/mt5historyordersget_py) · [約定履歴](https://www.mql5.com/en/docs/python_metatrader5/mt5historydealsget_py)
4. 照合日時、確認者、要求ID、注文番号、参照した記録、注文状態、約定数量、残数量と判定理由を残します。元の要求との対応が不明、履歴が取得できない、別の注文との区別がつかない、または数量に矛盾がある場合は `hold` を維持します。履歴が空の場合も、未約定を裏付ける終了記録が得られるまで保留します。

`inspect-mt5-demo` の数量と件数の集計は、建玉全体の確認に使います。個々の決済要求の確定には、上記の対応記録が必要です。照合結果は記録し、再送や運用再開の判断は別途行います。

## 回帰試験の保証範囲

固定済みモデルと学習済み標準化器に対し、予測時点より後の価格を変更・削除し、過去の予測が変わらないことを検査します。未来ラベルが実際に変わる入力も使います。再学習でモデル自体を変えた場合の過去予測不変は保証しません。

同一CPU／PyTorch版で、確率の絶対許容差は事前固定の`1e-6`、相対許容差0、分類は完全一致です。保存前後に加え、独立Pythonプロセスでも読戻し、fit・標準化再fit・optimizerへの到達を禁止した状態で推論します。版・ハードウェア・GPU間の完全一致は未検証です。

V1納品基準は`34d9b47534f6f05696987bf420f1904cb63a2b11`、固定ZIPのSHA-256は`A8539F9CBDC099CA4F9D8FE3FC8652843016E9479514DE505FDEA4F745EF0352`です。これは分離確認用の記録で、V2実行時の参照先ではありません。生成物・venvはソースへ同梱せず、実データ承認・運用承認・発注許可を生成しません。

## ファイル構成と今回の結果

| ファイル | 担当 |
| --- | --- |
| `src/project_genesis_v2/data.py` | 人工M15、UTC分割、連続入力窓、区間内4時間先ラベルと除外理由 |
| `src/project_genesis_v2/saved_csv.py`・`tests/test_saved_csv.py` | 保存済みUSD/JPY M15 CSVのオフライン読込、欠損記録、評価対象件数。`inspect-saved-csv` は品質検査のJSONだけを出し、`verify-saved-csv` はその `csv_sha256` とCSVの生バイト列を照合する |
| `src/project_genesis_v2/learning.py` | 学習区間専用の標準化、単方向GRU、学習、ラベル不要の推論 |
| `src/project_genesis_v2/artifact.py` | state_dict・標準化器・設定の保存と読戻し |
| `src/project_genesis_v2/saved_csv_backtest.py`・`tests/test_saved_csv_backtest.py` | 検査JSONのハッシュが一致したCSVだけを、学習多数派・1本モメンタム・取引なしでオフライン損益比較する。GRUの学習と発注はしない |
| `src/project_genesis_v2/pipeline.py`・`__main__.py`・`__init__.py` | 人工実験の実行・集計・CLI・版。保存済みCSVの検査、バイト照合、オフライン損益比較のコマンドも同じ入口 |
| `src/project_genesis_v2/comparison.py`・`tests/test_comparison.py` | 学習専用多数派・1本モメンタム・共通145件の集計と結合回帰 |
| `src/project_genesis_v2/trading.py`・`tests/test_trading.py` | 買いのみ・最大1ポジションのオフライン損益。実発注はしない |
| `dashboard.py`・`src/project_genesis_v2/dashboard_view.py` | 閲覧専用Streamlit入口・1画面の表示 |
| `src/project_genesis_v2/quality_view.py`・`quality_data.py`・`tests/test_quality_dashboard.py` | C・データ品質。検査JSONの欠損と、SHA-256と区間境界が一致したバックテストJSONのオフライン損益を表示する。CSVの再計算はしない |
| `src/project_genesis_v2/dashboard_data.py`・`tests/test_dashboard.py` | JSON照合・UTC結合・欠測表示・画面とエラーの回帰 |
| `requirements-dashboard.txt` | 学習コアから分けた画面用依存 |
| `tests/conftest.py`・`test_data.py`・`test_learning.py`・`test_artifact_and_cli.py` | 人工fixtureと直接回帰 |
| `pyproject.toml`・`requirements.txt`・`requirements-dev.txt`・`.gitignore` | 独立パッケージ・依存と生成物の除外 |

2026-12-05、Windows／Python 3.11.9・PyTorch 2.15.0+cpu・NumPy 2.4.6で、最終試験は **37 passed、失敗・error・skip各0、終了コード0**。初回34 passedに境界試験3件と未来入力への感度確認を追加した結果で、件数を合算しません。初期smoke時のNumPy不足警告はV2の依存明示で解消しました。

READMEのデモも終了コード0。各区間の入力窓161件／ラベル付き145件／入力履歴不足31件／ラベル区間外16件を確認しました。未来価格・未来ラベル変更後の過去70予測の最大差0、未来末尾削除時の最大差0、別Pythonプロセスの読戻し161予測の最大差0、分類完全一致、読戻し時fit／標準化再fit／optimizer呼出し0でした。デモ自身の保存前後最大差も0です。人工データ上の動作確認であり、実相場での予測性能ではありません。

同日のダッシュボード追加後、**追加22件＋既存37件＝59 passed、失敗・error・skip各0、終了コード0**を確認しました。既存37件を含む今回の回帰結果で、過去の件数は加算しません。実CLIから作成したJSONで、UTC結合、予測なし区間と末尾推論、基準モデル未評価、ファイル欠落・破損・形式／内容不一致、閲覧前後の成果物不変を検査しました。独立PythonでTorch・V1・MT5のimportを禁止しても画面が動くことを確認しています。追加中に極端に大きい整数のスコアで画面の数値検証が例外になる1件を再現し、不正数値として拒否するよう修正しました。修正前の1 failed、修正後の単独1 passedは最終59件と別の記録です。

実CLIのテスト区間は推論161件・ラベル付き評価145件・正解率91.03%・混同行列`[[62,10],[3,70]]`でした。基準モデルは未評価です。localhostのStreamlitへheadless Chromium（ブラウザー時区Asia/Tokyo、1440×1080）で接続し、主要項目、UTCグラフ、条件表、ファイル欠落エラーと正常表示への復帰を確認しました。HTTP 200・ブラウザー例外0・入力成果物の変更0です。このWindows上の確認であり、別PCや完全オフライン、異なる画面寸法の表示は未検証です。

その後の3方式比較追加では、学習ラベルのクラス別件数`[71,74]`から多数派をクラス1に固定しました。テスト区間の共通正解は`[72,73]`です。実CLIの`artifacts/gru-comparison-demo`から得た結果は次のとおりです。

| 方式 | 評価件数 | 正解率 | 予測クラス件数 `[0,1]` | 混同行列 `[[00,01],[10,11]]` |
| --- | ---: | ---: | --- | --- |
| GRU | 145 | 91.03% | `[65,80]` | `[[62,10],[3,70]]` |
| 学習多数派 | 145 | 50.34% | `[0,145]` | `[[0,72],[0,73]]` |
| 1本モメンタム | 145 | 64.83% | `[67,78]` | `[[44,28],[23,50]]` |

比較追加の直接試験は23 passed・終了コード0。表示配置の調整後の最終回帰は**追加23件＋既存59件＝82 passed、失敗・error・skip各0、終了コード0**でした。直接23件や途中の全件結果を最終82件へ重ねて加算しません。比較追加前とGRUの全区間の予測JSON・学習記録・ハイパーパラメータ・既存集計が一致し、学習・推論・保存モジュールと元の37件の試験ファイルは変更していません。既存の未評価試験は比較欄のない旧JSONを明示的に使い、その拒否・未評価境界を維持しました。

今回の実CLI生成JSONについて、Streamlit AppTestとlocalhostのheadless Chromiumの両方で3方式の表・混同行列・推論／評価件数の分離を確認しました。ブラウザーHTTP 200・例外0・閲覧による成果物変更0です。これらの精度・順位は人工データ上の比較で、実市場の性能、モデル昇格、実運用を承認するものではありません。V1納品ZIPと作業ツリーは不変です。

保存済みCSVの経路を追加したあとの全試験は、既存90件を含めて **110 passed、失敗・error・skip各0、終了コード0**（44.20秒）です。追加20件は人工CSVの読込、UTC拒否、不正OHLC・重複・逆順の拒否、欠損の記録、分割後の評価対象件数です。連続した576本では各区間の推論窓161件・評価対象145件でした。再学習、閾値変更、実ファイルの取得はしていません。過去の37件・59件・82件へはこの110件を加算しません。

## 公式参照（2026-12-05確認）

- [PyTorch GRU](https://docs.pytorch.org/docs/2.15/generated/torch.nn.GRU.html): 単方向、batch-first、初期隠れ状態と出力形状。
- [torch.load](https://docs.pytorch.org/docs/2.15/generated/torch.load.html): `weights_only=True`、CPUへのmap_location。実装ではstate_dictだけを保存・読戻しする。
- [PyTorch再現性](https://docs.pytorch.org/docs/2.15/notes/randomness.html): 異なる版・プラットフォーム・CPU/GPUでの再現性は一般には保証されない。
- [Streamlit AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest): 保存済みCLI出力を用いた画面要素・切替・エラーの試験。
- [Streamlit Altair chart](https://docs.streamlit.io/develop/api-reference/charts/st.altair_chart): UTC軸を明示した2段の時系列表示。
