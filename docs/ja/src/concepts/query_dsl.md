# Query DSL

Laurus は統合 Query DSL（Domain Specific Language）を提供しており、Lexical（キーワード）検索と Vector（意味的）検索を単一のクエリ文字列で記述できます。`UnifiedQueryParser` は入力を Lexical 部分と Vector 部分に分割し、適切なサブパーサーに委譲します。

## 概要

```text
title:hello AND content:"cute kitten"^0.8
|--- lexical --|    |--- vector --------|
```

Vector 句と Lexical 句の区別は、フィールド名に基づいて行われます。スキーマ上でベクトルフィールドとして定義されたフィールド名が指定された場合、その句は Vector クエリとして扱われます。

### フィールド検証

クエリ中の `field:value` 句は、パース時にスキーマと照合されます。スキーマに**宣言されていない**フィールドを参照したクエリは、結果が黙って空になるのではなく、エラーとして返されます。これにより typo（例: `title:hello` のつもりで `titl:hello`）を早期に検出できます。

未知のフィールドを含むドキュメントを受け付けたい場合は、スキーマの [`dynamic_field_policy`](./schema_and_fields.md#動的スキーマ) を設定して、投入時にフィールドを追加する動作を有効にしてください。一度フィールドがスキーマに登録されれば、それを参照するクエリは正常に動作します。

組み立て済みの lexical クエリ（`SearchQuery::Lexical` のクエリオブジェクトと DSL 文字列、ハイブリッド検索の lexical の部分）と `filter_query` も検証されます（[#1635](https://github.com/mosuka/laurus/issues/1635)）。読めるのはスキーマの lexical フィールドと `_id` だけです。スキーマにないフィールドと、lexical クエリが当たりえないベクトルフィールドは、`InvalidArgument` で拒否されます。語だけの句はスキーマの `default_fields` に展開されるので、削除した既定のフィールドには届きません。

### 上限

1 つの要求の上限を超えるクエリは、検索や埋め込みの前に `InvalidArgument`（HTTP 400）で拒否されます（Issue #1965）。

- 節が 1024 個を超える。組み立てた後の lexical の節（2 つのデフォルトフィールドに展開された語は 2 個）と vector の節を合わせて数えます。
- グループの入れ子が 30 段を超える（geo の形の括弧はさらに 2 段まで）。
- fuzzy の語の編集距離が 2 を超える（`roam~3`）。

はじめの 2 つは engine の `QueryLimits` の既定値で（[Engine → クエリの上限](../laurus/engine.md#クエリの上限)）、server は [`[index.query_limits]`](../laurus-server/configuration.md#indexquery_limits-セクション) から設定します。

## Lexical クエリ構文

Lexical クエリは、完全一致または近似のキーワードマッチングを使用して転置インデックスを検索します。

### Term クエリ

フィールド（またはデフォルトフィールド）に対して単一のタームをマッチングします。

```text
hello
title:hello
```

フィールドのアナライザーが引用符なしの語を複数のトークンに分割する場合
（例: 形態素解析（Lindera）アナライザーを通した日本語の文、あるいは
デフォルトの `\w+` トークナイザーを通した `rust-lang` のようなハイフン
入り単語）、それらのトークンは正確な語順のフレーズとしてではなく
`OR` で結合されます（Lucene の `match` クエリと同様）。厳密な隣接一致
が必要な場合は、引用符付きの[フレーズクエリ](#フレーズクエリ)を使用してください。

DSL の特殊文字（`+ - ! ( ) { } [ ] ^ " ~ * ? : \ /`）の前のバックスラッシュは、その文字をタームの一部にします。`title:a\:b` はターム `a:b` を、`title:a\\b` はターム `a\b` を検索します。バックスラッシュは、Lucene のクエリパーサーと同じく、フィールドのアナライザーがタームを読む前に取り除かれます。[ファジークエリ](#ファジークエリ)のターム（`title:a\:b~1`）でも同じです。Issue #1754 までは取り除かれなかったので、`keyword` のように値を丸ごと 1 つのタームにするアナライザーのフィールドでは、`title:a\:b` が `a\:b` を検索していました。

### ブーリアン演算子

大文字で書いた `AND` と `OR` で句を結合します。

```text
title:hello AND body:world
title:hello OR title:goodbye
```

`AND`・`OR`・[`NOT`](#必須--禁止句) は、Lucene のクエリパーサーと同じく、大文字で書いた独立した語のときだけ演算子です。`and`・`Or`・`ANDROID`・`NOTE` は語として検索します。以前は大文字小文字を問わず演算子として読み、ほかの句の後ではこれらで始まる語を分けていたため、`apple android` は `apple AND roid`、`apple orange` は `apple OR ange` を検索していました（Issue #1747）。

`AND` は対称的に動作します。両側の句を必須（`Must`）にマークするため、`title:hello AND body:world` は **両方** の句にマッチするドキュメントだけを返します。連鎖（`a AND b AND c`）でも 3 つすべてが必須となります。ただし `+`（必須）または `-`（禁止）が明示されている句は元の意図が維持され、`AND` で上書きされることはありません。

明示的な演算子なしでスペース区切りされた句は、暗黙的なブーリアン（スコアリング付きの OR として動作）を使用します。例えば `a b AND c` は「`a` は任意、`b` と `c` の両方が必須」と解釈されます。

### 必須 / 禁止句

`+`（必ずマッチ）と `-`（マッチ禁止）を使用します。

```text
+title:hello -title:goodbye
```

大文字の `NOT` は、`-` と同じく、後ろの句を禁止します（Issue #1747）。

```text
title:hello NOT title:goodbye
title:hello AND NOT title:goodbye
NOT (title:hello OR title:goodbye)
```

`a NOT b` と `a OR NOT b` は `a -b`、`a AND NOT b` は `+a -b` と同じです。後ろに句のない `NOT` は語です。この語そのものを検索するには、小文字で書く（`not`）か、引用符で囲む（`"NOT"`）か、フィールド名の後に書きます（`title:NOT`）。`StandardAnalyzer` は `not` を stop word として除くので、この語を持てるのは、それを残す analyzer のフィールドだけです。

`-title:goodbye` のように `-` または `NOT` の句だけのクエリは、ほかのすべてのドキュメントにマッチし、Elasticsearch と同じく、どのドキュメントのスコアも 0 です。除外する句はスコアを持ちません（Issue #1744）。以前は、1 つのドキュメントに 1 回だけ現れる語のスコアを付けていて、その値はインデックスが大きいほど大きくなりました。

句を採点せずに必須にするには、`+clause^=0` と書きます（[定数スコア](#定数スコア)を参照）。

### フレーズクエリ

ダブルクォートを使用して正確なフレーズをマッチングします。オプションの近接度（`~N`）で、ターム間に N 語を許可します。

```text
"hello world"
"hello world"~2
```

多値テキストフィールドでは、フレーズ（および `~N` の近接ウィンドウ）は、`N` がフィールドの `position_increment_gap`（デフォルト 100）に達しない限り、ある要素から次の要素へまたぐことはありません。

`N` は 0 から 4294967295（32 ビットの符号なし整数の最大値）までの数です。それより大きい数は、`N` を無視する引用符付きの値（下記）でも `InvalidArgument`（HTTP 400）で拒否されます。以前はエラーにならずに 0（完全一致のフレーズ）になっていました（Issue #1570）。

引用符で囲んだ値がフィールドのアナライザーで 1 トークンになる場合は、[Term クエリ](#term-クエリ)と同じ完全一致になります（`~N` は無視されます）。引用符なしの形では書けない値、たとえば `.`、`/`、`:` を含むパス・URL・ID を `keyword` フィールドで検索するときは、この形を使います。

```text
path:"file:///notes/a.md"
links:"https://example.com/a"
```

引用符の中では、Lucene のクエリパーサーと同じく、バックスラッシュが次の 1 文字をどの文字でもそのままの文字にします。`"say \"hi\""` はフレーズ `say "hi"` に、`\\` はバックスラッシュになり、ほかの文字の前のバックスラッシュは、フィールドのアナライザーがフレーズを読む前に取り除かれます。このため `"C:\temp"` は `C:temp` を検索し、バックスラッシュを含むパスは `"C:\\temp"` と書きます。閉じの引用符の前にバックスラッシュがあるとフレーズが閉じず、クエリはパースエラーになります。引用符で囲んだ[範囲の境界](#範囲クエリ)と[ベクトルの値](#基本構文)も、同じくエスケープを読みます。Issue #1758 までは、引用符の中は次の `"` で終わり、中のバックスラッシュはそのまま 1 文字として残っていました。

`SynonymGraphFilter` のように、フィールドのアナライザーが 1 つの位置に複数のトークンを積む場合、それらはその位置の代替語になります。`big` と `large` を同義語とすると、`"big"` はどちらかの語を含む文書にマッチし、`"a big dog"` は「a large dog」にもマッチします。1 つの位置の代替語は合算ではなく 1 つのブレンドされたターム（`SynonymQuery`）としてスコア付けされるため、`big` と `large` の両方を含む文書が `big` を 2 回含む文書より高いスコアになることはありません。複数語の同義語は代替語ごとに 1 つのフレーズになり、どれか 1 つがマッチすれば値がマッチします。`ml` と `machine learning` を同義語とすると、`"ml"` は `ml` か、フレーズ `machine learning` にマッチします。これらのフレーズは 1 つずつではなくグラフに沿ってまとめてマッチするので、値が生むフレーズの数に上限はなく、文書はいくつのフレーズを含んでも 1 つのフレーズとしてスコアが付きます。[同義語展開](analysis.md#同義語展開)を参照してください。

2 位置以上のフレーズはタームの位置情報（ポジション）を比較します。ポジションは `term_vectors: true`（デフォルト）のフィールドにだけ保存されます。`term_vectors: false` のフィールドに対するフレーズは、0 件を返すのではなくクエリエラーで拒否されます。フィールドを指定しないフレーズがデフォルトフィールドに展開され、その中に `term_vectors: false` のフィールドが含まれる場合も同様です。上の `"ml"` のように、複数語の同義語でフレーズになる引用符付きの語も同様です。

### ファジークエリ

編集距離を使用した近似マッチング。`~` に続けてオプションで最大編集距離を指定します。

```text
roam~
roam~2
```

数を省くと、最大編集距離は 2 です。数は Lucene・Elasticsearch・Solr と同じく 0・1・2 のどれかで、それより大きい数は `InvalidArgument`（HTTP 400）で拒否されます。Issue #1965 までは 4294967295 までの数を受け付け、2 を超えるとフィールドのすべてのタームを動的計画法で調べていました。Issue #1570 より前は、256 以上の数がエラーにならずに 2 になっていました。

クエリは、マッチしたタームのうち近い順に 50 個（完全に一致するタームが先頭、同じ近さなら文書頻度の高い順）のドキュメントを見つけます。近いタームほど重く、どれだけ希少かはスコアに関わりません（[FuzzyQuery](search/lexical_search.md#fuzzyquery) を参照）。`-roam~` のような除外は、マッチするすべてのタームが対象です。Issue #1740 までは、マッチするすべてのタームのドキュメントを見つけ、希少な綴り違いを、頻出する語より上位にしていました。

### ワイルドカードクエリ

`?`（1 文字）と `*`（0 文字以上）を使用します。

```text
te?t
test*
```

どちらも、改行を含むどの文字にもマッチします。ワイルドカードはタームと同じ文字（`-`、`'`、エスケープした特殊文字を含む）を受けるので、Lucene と同じく、`a-b*`、`it's*`、`foo*-bar` はそれぞれ 1 つのワイルドカードです。`bar` を除くには、`-` の前に空白を入れます（`foo* -bar`）。DSL の特殊文字（`+ - ! ( ) { } [ ] ^ " ~ * ? : \ /`）の前のバックスラッシュは、その文字をそのままの文字にします。`te\*t*` は `te*t` で始まるタームにマッチします。Issue #1745 までは、ワイルドカードが文字・数字・`_` 以外の文字の手前で終わり、残った単独の `*` が既定のフィールドのすべてのタームにマッチしていました。また、`*` と `?` は改行にマッチしませんでした。

ワイルドカードは、マッチするタームがいくつあっても、そのどれかを含むすべてのドキュメントにマッチします。スコアはどのマッチもブーストの値です（`^` で指定しなければ `1.0`）。以前は、マッチしたタームのうち文書頻度の低い 50 個のドキュメントだけが見つかっていました（Issue #1740）。マッチするタームが多いほど検索に時間がかかり、`?` か `*` で始まるパターンは、そのフィールドのすべてのタームと比べられます。

### 範囲クエリ

包含的な `[]` または排他的な `{}` の範囲指定。数値フィールドや日付フィールドに有用です。

```text
price:[100 TO 500]
date:{2024-01-01 TO 2024-12-31}
price:[* TO 100]
```

#### 数値の境界

パーサーはスキーマを持たないため、範囲の種類は境界から決まります。境界が数になるのは、数字で書かれているとき、つまり符号（省略可）の後に数字が続き、小数部と指数部を付けてもよい形（`100`、`-1.5`、`+5`、`.5`、`1e3`）のときです。数の境界を持つ範囲は `NumericRangeQuery` を構築し、定数スコアでフィールドの BKD tree に対して評価されます。

```text
# 符号・小数部・指数部
price:[-1.5 TO 1e3]

# * でその側を開放する（-inf や inf という書き方はない）
price:[* TO 100]
```

- `nan`、`inf`、`infinity` は、大文字小文字や符号にかかわらず、数ではなく単語です。開放する側には `*` を書きます（`price:[-inf TO 100]` ではなく `price:[* TO 100]`）。
- 数の境界と、数でも `*` でもない境界を混ぜた範囲（`price:[100 TO abc]`、`price:[nan TO 100]`）は、パースエラー（HTTP 400）になります。以前は、そのような境界の側が開放されていました（Issue #1591）。
- 64 ビット浮動小数点数に収まらない数（`1e400` など）は、無限大の境界にはならず、`InvalidArgument`（HTTP 400）で拒否されます。`0` と区別できないほど小さい数（`1e-400` など）は `0` になります。
- 境界を引用符で囲んでも、種類は変わりません。`price:["100" TO 500]` は数値の範囲です。引用符で囲んだ境界は、[フレーズ](#フレーズクエリ)と同じくエスケープを読みます（Issue #1758）。

#### 日付・日時の境界

境界が日時リテラルである範囲は `DateTimeRangeQuery` を構築し、数値範囲と同様に定数スコアでフィールドの BKD tree に対して評価されます。数値でない境界は、次の順に解釈を試みます。

| 形式 | 例 | 解釈 |
| :--- | :--- | :--- |
| RFC 3339 | `2024-01-01T00:00:00Z`、`2024-01-01T09:00:00.5+09:00` | 小数秒可。オフセット付きは UTC に正規化 |
| オフセットなし日時 | `2024-01-01T09:00:00`、`2024-01-01T09:00:00.5` | `YYYY-MM-DDTHH:MM:SS[.fff]`。UTC として解釈 |
| 日付のみ | `2024-01-01` | `YYYY-MM-DD`。その日の `00:00:00` UTC（Lucene / Elasticsearch のデフォルト） |

```text
# 日付のみの境界（上限は 2024-12-31T00:00:00Z。下記参照）
created_at:[2024-01-01 TO 2024-12-31]

# オフセット付き RFC 3339（09:00+09:00 は 00:00Z）
created_at:[2024-06-15T09:00:00+09:00 TO 2024-06-16T09:00:00+09:00]

# オフセットなし日時は UTC。* で上限を開放
created_at:[2024-06-15T12:34:56 TO *]

# 両端を含まない
created_at:{2024-01-01 TO 2025-01-01}
```

- 日付のみの境界はその日の 0 時（UTC）を意味するため、`[2024-01-01 TO 2024-12-31]` は `2024-12-31T00:00:00Z` を含み、同日のそれ以降は含みません。年全体を対象にするには、上限に時刻を付ける（`[2024-01-01 TO 2024-12-31T23:59:59.999999]`）か、翌日を上限とする排他的範囲（`{2024-01-01 TO 2025-01-01}`。`{}` は下限の瞬間 `2024-01-01T00:00:00Z` も除外する点に注意）を使います。
- `*` はその側を開放します。
- 数の境界（[数値の境界](#数値の境界)）は従来どおり数値範囲です。`DateTime` フィールドではエポック秒として扱われ、`NumericRangeQuery` を構築します。
- 数値の境界と日時の境界の混在（`[1704067200 TO 2024-12-31]`）や、日時の境界と日時リテラルでない文字列の混在（`[2024-01-01 TO tomorrow]`）は、黙って空の結果を返すのではなくパースエラーになります。数値でも日時リテラルでもない境界の範囲（`title:[A TO Z]`）は従来どおりパースは通りますが、何にもマッチしません。

> ドキュメント投入時のテキストから `DateTime` フィールドへの型変換は RFC 3339 のみを
> 受け付けます。オフセットなし日時と日付のみの形式はクエリリテラル専用です。

### 2D 地理クエリ（`geo_*`)

5 種類の関数形式を `Geo`（2D 緯度 / 経度）フィールドに対して使えます。
緯度・経度は度単位、距離はメートル単位の符号付き浮動小数点数、`k` は符号なし整数：

```text
location:geo_distance(lat, lon, distance_m)
location:geo_bbox(min_lat, min_lon, max_lat, max_lon)
location:geo_nearest(lat, lon, k)
location:geo_polygon((lat, lon, lat, lon, ...), (lat, lon, ...), ...)
location:geo_polyline((lat, lon, lat, lon, ...), distance_m)
```

| 形式 | 動作 |
| :--- | :--- |
| `geo_distance(lat, lon, distance_m)` | 中心 `(lat, lon)` から `distance_m` メートル以内の格納済み座標を返す |
| `geo_bbox(min_lat, min_lon, max_lat, max_lon)` | 緯度・経度の矩形（端を含む）に含まれる格納済み座標を返す。`min_lon > max_lon` のときはボックスが日付変更線（±180°）をまたぐ（GeoJSON と同じ）。端がちょうど ±180° のときは、どちらの符号で保存された点にもマッチする |
| `geo_nearest(lat, lon, k)` | 格納済み座標が `(lat, lon)` に最も近い `k` 件を、`geo_distance` と同じ距離で選んで返す（Issue #2142）。[近い順の検索とほかの句](#近い順の検索とほかの句)を参照。点数は `1 / (1 + d / 1000)`（`d` は最も近い点の距離。メートル） |
| `geo_polygon((lat, lon, ...), (lat, lon, ...), ...)` | 多角形の中の格納済み座標を返す（Issue #1596）。最初の環が外周、続く環が穴で、それぞれ緯度と経度の組の並び（閉じていてもいなくてもよく、異なる点が 3 つ以上）。Lucene と同じく、外周の辺と頂点の上の点はマッチし、穴の辺と頂点の上の点はマッチしない。辺は 2 つの頂点の間の近いほうを通るので、170 度から -170 度への辺は日付変更線をまたぐ。180 度より広い辺には間に頂点を置く必要があり、極を囲む環は拒否する。点数はどの一致も boost の値 |
| `geo_polyline((lat, lon, ...), distance_m)` | 頂点を順につないだ折れ線から `distance_m` メートル以内の格納済み座標を返す（Issue #1596）。頂点は 1 つ以上の緯度と経度の組。距離は `geo_distance` と同じく地表の距離で、各辺は 2 つの頂点の間の短いほうの大円の弧。垂線の足が辺の外に出る点は近い端までを測るので、端と角は丸くなる。多角形の辺は緯度・経度の上の直線だが、折れ線の辺は大円に沿うので、`(10, 0)` から `(10, 170)` への辺は北緯 63.7 度の近くを通る。頂点が 1 つなら `geo_distance` と同じ。対蹠点（とそこから約 640 m 以内）を結ぶ辺は、最短の弧が 1 つに決まらないので拒否する。日付変更線をまたぐ辺に特別な書き方は要らない。点数は `1 - d / distance_m`（`d` は最も近い点の距離） |

例：

```text
# 東京から 10 km（= 10 000 m）以内（35.6895, 139.6917）
location:geo_distance(35.6895, 139.6917, 10000)

# 軸並行緯度・経度範囲
location:geo_bbox(35.0, 139.0, 36.0, 140.0)

# 東京に最も近い 10 件
location:geo_nearest(35.6895, 139.6917, 10)

# 東京に最も近いカフェ 10 件
+category:cafe +location:geo_nearest(35.6895, 139.6917, 10)

# 日付変更線をまたぐボックス: 東経 175 度から西経 175 度まで
location:geo_bbox(-20.0, 175.0, -15.0, -175.0)

# 正方形の穴のある正方形
location:geo_polygon((35.0, 139.0, 35.0, 140.0, 36.0, 140.0, 36.0, 139.0),
                     (35.4, 139.4, 35.4, 139.6, 35.6, 139.6, 35.6, 139.4))

# 太平洋の上: 170 度から -170 度への辺が日付変更線をまたぐ
location:geo_polygon((-20.0, 170.0, -20.0, -170.0, -10.0, -170.0, -10.0, 170.0))

# 東京から名古屋を経て大阪へ向かう経路から 2 km 以内
location:geo_polyline((35.68, 139.76, 35.17, 136.91, 34.69, 135.50), 2000)
```

> クエリ対象フィールドはスキーマで `Geo` フィールドとして宣言されている必要が
> あります。緯度は `[-90, 90]`、経度は `[-180, 180]` の範囲外を拒否します。

#### 近い順の検索とほかの句

`geo_nearest` と `geo3d_nearest` は、ほかの句に合うドキュメントの中から `k` 件を
選びます（Issue #2142）。ほかの句は、選んだ `k` 件のうち何件を残すかではなく、
*どの* `k` 件を選ぶかを決めます：

| クエリ | 返すもの |
| :--- | :--- |
| `+category:cafe +location:geo_nearest(lat, lon, 10)` | 最も近いカフェ 10 件 |
| `category:cafe AND location:geo_nearest(lat, lon, 10)` | 同上 |
| `-category:cafe +location:geo_nearest(lat, lon, 10)` | カフェ以外で最も近い 10 件 |
| `category:cafe +location:geo_nearest(lat, lon, 10)` | 種類を問わず最も近い 10 件。`+` の無い句は任意で、その中のカフェに点数を足す |
| `category:cafe location:geo_nearest(lat, lon, 10)` | すべてのカフェと、種類を問わず最も近い 10 件。どちらの句も任意 |
| `category:cafe -location:geo_nearest(lat, lon, 10)` | 最も近いカフェ 10 件を除いた、すべてのカフェ |
| `+(category:cafe OR category:bakery) +location:geo_nearest(lat, lon, 10)` | カフェとパン屋のうち最も近い 10 件 |

近い順の句どうしは、互いを絞りません。それぞれが自分の `k` 件を選びます。規則の
全体と、遅くなる検索については
[GeoNearestQuery](search/lexical_search.md#geonearestquery) を参照してください。

### 3D 地理クエリ（`geo3d_*`）

5 種類の関数形式を `Geo3d`（3D ECEF 直交座標）フィールドに対して使えます。
`k` 以外の引数はすべてメートル単位の符号付き浮動小数点数、`k` のみ符号なし整数：

```text
position:geo3d_distance(x, y, z, distance_m)
position:geo3d_bbox(min_x, min_y, min_z, max_x, max_y, max_z)
position:geo3d_nearest(x, y, z, k)
position:geo3d_polyline((x, y, z, x, y, z, ...), distance_m)
position:geo3d_polygon((x, y, z, x, y, z, ...), (x, y, z, ...), ...)
```

| 形式 | 動作 |
| :--- | :--- |
| `geo3d_distance(x, y, z, distance_m)` | `(x, y, z)` から `distance_m` メートル以内の格納済みポイントを返す |
| `geo3d_bbox(min_x, min_y, min_z, max_x, max_y, max_z)` | 軸並行 3D ボックスに含まれる格納済みポイントを返す |
| `geo3d_nearest(x, y, z, k)` | [ほかの句に合うドキュメント](#近い順の検索とほかの句)のうち、`(x, y, z)` に最も近い `k` 件をユークリッド距離で選んで返す。点数は `1 / (1 + d / 1000)`（`d` は最も近い点の距離） |
| `geo3d_polyline((x, y, z, ...), distance_m)` | 頂点 `(x, y, z)`（1 つ以上）を順につないだ線分から `distance_m` メートル以内の格納済みポイントを返す（Issue #1596）。辺は弦なので、長さ `L` の辺の中ほどは地表から約 `L² / 8R` 下を通る（100 km の辺で 196 m）。頂点が 1 つなら `geo3d_distance` と同じ。点数は `1 - d / distance_m`（`d` は最も近い点の距離） |
| `geo3d_polygon((x, y, z, ...), (x, y, z, ...), ...)` | 地球の中心から見た方向が多角形の内側にある格納済みポイントを、高さによらず返す（Issue #1761）。最初の ring が外周で、ほかは穴。どの ring も 3 つ以上の頂点 `(x, y, z)` で、閉じても閉じなくてもよく、頂点は方向だけを使う。辺は Lucene の spatial3d と同じく、中心と辺の 2 頂点を通る平面の上にある。外周の辺の上の点は一致し、穴の辺の上の点は一致しない。多角形は半球に収まる必要がある。どのヒットも boost で採点する |

例：

```text
# 東京タワーから 5 km 以内（ECEF 座標）
position:geo3d_distance(-3955182, 3350553, 3700276, 5000)

# 軸並行 ECEF バウンディングボックス内
position:geo3d_bbox(-4000000, 3300000, 3650000, -3900000, 3400000, 3750000)

# 最も近い 10 件
position:geo3d_nearest(-3955182, 3350553, 3700276, 10)

# 飛行経路から 500 m 以内（ECEF 座標）
position:geo3d_polyline((-3955182, 3350553, 3700276, -3940000, 3360000, 3710000), 500)

# 北緯 35〜36 度、東経 139〜140 度の四角形の上空。高さは問わない
# （角は地表の点。ECEF 座標）
position:geo3d_polygon((-3947453, 3431469, 3637867, -4006739, 3362054, 3637867, -3957385, 3320640, 3728192, -3898829, 3389200, 3728192))
```

> クエリ対象フィールドはスキーマで `Geo3d` として宣言されている必要があります。
> 座標系・WGS84 変換ヘルパー・詳細な意味論については
> [3D 地理検索](geo3d.md) を参照してください。

### ブースト

`^` で句のウェイトを増加させます。

```text
title:hello^2
"important phrase"^1.5
rus*^3
rust~1^2
(title:hello title:world)^2
```

ブーストは、語、フレーズ、fuzzy と wildcard の語、グループに付けられます。range と geo の句には付けられません。ブーストは句のスコアに掛かり、数字と省略できる小数部で書くので、負になることはありません。`0` では、一致した文書がスコア `0` で残ります。40 個の `1` のように 32 ビットの浮動小数点数に収まらない数は、`null` のスコアを返すのではなく、`InvalidArgument`（HTTP 400）で拒否されます（Issue #1550）。Rust の API で組み立てたクエリも同じ規則で、ブーストは有限で `0` 以上でなければなりません（`-0.0` は拒否されます）。以前は、fuzzy と wildcard の語のブーストは捨てられていました。有限でも非常に大きいブーストは、スコアを無限大にあふれさせることがあり、そのときもスコアは `null` になります。上限はありません。

フィールドのアナライザーも、Lucene のクエリの解析と同じく語に重みを付けます。語やフレーズには、その文字列を解析したトークンのブーストが、`^` のブーストに掛けて付きます（Issue #1701）。ブーストが `2` の `boost` トークンフィルターがあれば、`title:hello` はフィルターの無いときの `title:hello^2` と同じスコアになり、`title:"hello world"` は 2 つのトークンのブーストの積の `^4` と同じになります。1 つの位置に重なるトークン（シノニム）は、Lucene の `SynonymQuery` と同じく 1 つの語として採点されます（Issue #1704）。ブーストの最大値がスコアに掛かり、各トークンのブーストを最大値で割った値が、その語の出現の重みになります。原語が `1`、シノニムが `0.8` なら、シノニムの 1 回の出現は `0.8` 回と数えます。重なるトークンのブーストがすべて同じなら、スコアに掛かるだけです。フレーズの中の重なる位置は、ブーストの最大値を使います。重みが文書の順位に効くのは、フィールドの索引にシノニムが無いとき（検索の時だけのシノニム）です。索引の時にもシノニムを展開すると、一致する文書はどれもすべての候補を持つので、重みはどの文書のスコアも同じように下げます。アナライザーが複数語のシノニムの経路を 2 つ以上足すフレーズは、Lucene が経路ごとのフレーズにブーストを付けるのと同じく、各経路をそのトークンのブーストの積で重み付けします（Issue #1704）。積の最大がスコアに掛かり、一致は、その最初の語の位置で一致する経路の積の最大を、積の最大で割った値と数えます。ブーストが `2` の `boost` フィルターなら、2 トークンの経路は 3 トークンの経路の半分の重みです。経路ごとのフレーズのスコアを足す Lucene と違い、経路はまとめて 1 つのフレーズとして採点されます。索引の時にはトークンのブーストを使いません。Issue #1701 より前は、どのトークンのブーストもスコアに届いていませんでした。

グループのブーストは、句の数や入れ子によらず、Lucene と同じく中のブーストに掛け合わされます。`(title:hello^2)^3` と `(title:hello^2 title:world)^3` では、どちらも `hello` のブーストは 6 です。`((title:hello^2)^3)^4` では 24 で、`(title:hello^2)^1` は 2 のままです。積が 32 ビットの浮動小数点数に収まらない 2 つのブーストは、それだけ大きい 1 つのブーストと同じく、`InvalidArgument` で拒否されます。Issue #1568 より前は、1 句だけのグループと、グループを囲むグループは、中のブーストを置き換えていました。そのため、`(title:hello^2)^3` のブーストは 3、`((title:hello^2)^3)^4` は 4 でした。

### 定数スコア

`^=` で、句のすべての一致を、関連度によらず一定のスコアで採点します。Solr と同じ書き方です（Issue #580）。

```text
title:rust^=2
+category:book^=0 title:rust
(title:rust OR title:go)^=1.5
```

`^=` は `^` と同じ所に付けられます。語、フレーズ、fuzzy と wildcard の語、グループです。値はブーストと同じ数で、`^` と `=` の間に空白は入れません。1 つの句に付けられるのはどちらか一方で、`title:rust^=2^3` と `title:rust^2^=3` は構文エラーです。句は `^=` の無いときと同じ文書に一致し、各一致は [`ConstantScoreQuery`](search/lexical_search.md#constantscorequery) を通して定数で採点されます。`title:rust^=2` では、title に `rust` を含む文書のスコアはどれも 2 で、ほかの句と並べれば、その 2 がほかの句のスコアに足されます。複数の既定のフィールドにまたがる句も、定数をフィールドごとではなく 1 回だけ足します。

`+clause^=0` はフィルターです。必須の句で、スコアに何も足しません。Rust の API の `Filter` の句と同じです。ほかの句と並べれば、検索はこれを `Filter` の句として、フィルターのキャッシュから、採点せずに扱います。`+category:book^=0 title:rust` は本を見つけ、`title:rust` だけで順位を付けます。

定数を囲むブーストは定数に掛かり、定数の中のブーストはスコアに効きません。`(title:rust^=2)^3` のスコアは 6、`(title:rust^2)^=3` は 3 です。フィールドのブースト（`field_boosts`）は定数を変えません。

`^=` の付いた fuzzy の語は、`Filter` の句の中と同じく、距離内のすべての語に一致します。採点する fuzzy の語のように、近い語だけ（既定で 50 個、[ファジークエリ](#ファジークエリ)を参照）には絞りません。

ベクトルの句には `^` のウェイトを付けられますが、定数は付けられません。統合 DSL は `content:cats^=2` を、どの句も埋め込む前に、句を名指しした `InvalidArgument`（HTTP 400）で拒否します。

### グルーピング

括弧でサブ式を囲みます。

```text
(title:hello OR title:hi) AND body:world
```

### Lexical PEG 文法

完全な Lexical 文法（[parser.pest](https://github.com/mosuka/laurus/blob/main/laurus/src/lexical/query/parser.pest)）:

```pest
query          = { SOI ~ boolean_query ~ EOI }
boolean_query  = { clause ~ (boolean_op ~ clause | clause)* }
clause         = { required_clause | prohibited_clause | sub_clause }
required_clause   = { "+" ~ sub_clause }
prohibited_clause = { ("-" | not_op) ~ sub_clause }
sub_clause     = { grouped_query | field_query | term_query }
grouped_query  = { "(" ~ boolean_query ~ ")" ~ boost? }
boolean_op     = @{ ("AND" | "OR") ~ !keyword_tail }
not_op         = @{ "NOT" ~ !keyword_tail }
field_query    = { field ~ ":" ~ field_value }
field_value    = { geo3d_query | geo_query | range_query | phrase_query
                 | fuzzy_term | wildcard_term | simple_term }
geo3d_query    = { geo3d_distance | geo3d_bbox | geo3d_nearest | geo3d_polyline
                 | geo3d_polygon }
geo3d_distance = { ^"geo3d_distance" ~ "(" ~ signed_float ~ "," ~ signed_float
                 ~ "," ~ signed_float ~ "," ~ signed_float ~ ")" }
geo3d_bbox     = { ^"geo3d_bbox" ~ "(" ~ signed_float ~ "," ~ signed_float
                 ~ "," ~ signed_float ~ "," ~ signed_float ~ ","
                 ~ signed_float ~ "," ~ signed_float ~ ")" }
geo3d_nearest  = { ^"geo3d_nearest" ~ "(" ~ signed_float ~ "," ~ signed_float
                 ~ "," ~ signed_float ~ "," ~ unsigned_int ~ ")" }
geo3d_polyline = { ^"geo3d_polyline" ~ "(" ~ geo_vertices ~ "," ~ signed_float ~ ")" }
geo3d_polygon  = { ^"geo3d_polygon" ~ "(" ~ geo_vertices ~ ("," ~ geo_vertices)* ~ ")" }
geo_query      = { geo_distance | geo_bbox | geo_nearest | geo_polygon | geo_polyline }
geo_distance   = { ^"geo_distance" ~ "(" ~ signed_float ~ "," ~ signed_float
                 ~ "," ~ signed_float ~ ")" }
geo_bbox       = { ^"geo_bbox" ~ "(" ~ signed_float ~ "," ~ signed_float
                 ~ "," ~ signed_float ~ "," ~ signed_float ~ ")" }
geo_nearest    = { ^"geo_nearest" ~ "(" ~ signed_float ~ "," ~ signed_float
                 ~ "," ~ unsigned_int ~ ")" }
geo_polygon    = { ^"geo_polygon" ~ "(" ~ geo_vertices ~ ("," ~ geo_vertices)* ~ ")" }
geo_polyline   = { ^"geo_polyline" ~ "(" ~ geo_vertices ~ "," ~ signed_float ~ ")" }
geo_vertices   = { "(" ~ signed_float ~ ("," ~ signed_float)* ~ ")" }
phrase_query   = { "\"" ~ phrase_content ~ "\"" ~ proximity? ~ boost? }
phrase_content = @{ ("\\" ~ ANY | !"\"" ~ ANY)* }
proximity      = { "~" ~ number }
fuzzy_term     = { term ~ "~" ~ fuzziness? ~ boost? }
wildcard_term  = { wildcard_pattern ~ boost? }
wildcard_pattern = @{ escaped_char* ~ wildcard_char
                    ~ (escaped_char | wildcard_char)* }
simple_term    = { term ~ boost? }
boost          = { constant_score | "^" ~ boost_value }
constant_score = { "^=" ~ boost_value }
```

## Vector クエリ構文

Vector クエリは、解析時にテキストをベクトルにエンベディングし、類似性検索を実行します。

### 基本構文

```text
field:"text"
field:text
field:"text"^weight
```

| 要素 | 必須 | 説明 | 例 |
| :--- | :---: | :--- | :--- |
| `field:` | **はい** | 対象のベクトルフィールド名（スキーマでベクトルフィールドとして定義されている必要があります） | `content:` |
| `"text"` または `text` | **はい** | エンベディングするテキスト（クォート付きまたはクォートなし）。統合 DSL では、クォートなしの値は空白か括弧で終わるので、`(content:cats)` はそのままグループを閉じる。空白や括弧を含めるときはクォートで囲む（Issue #1377）。クォートの中では、[フレーズ](#フレーズクエリ)と同じくバックスラッシュが次の 1 文字をそのままの文字にするので、`\"` はクォートを終えず、テキストはバックスラッシュを除いてエンベディングされる（Issue #1758）。エンベダーが `NaN` や無限大の成分を持つベクトルを返すと、句を埋め込んだ時点で検索は `InvalidArgument`（HTTP 400）で失敗する（Issue #1573）。フィールドと次元の違うベクトルを返した場合も、DSL を解析した時点で、データによらず同じく失敗する（Issue #1575） | `"cute kitten"`、`python` |
| `^weight` | いいえ | スコアウェイト（デフォルト: 1.0）。32 ビットの浮動小数点数に収まらない数は、どの句も埋め込む前に `InvalidArgument`（HTTP 400）で拒否されます。範囲は[ウェイト](search/vector_search.md#ウェイト)を参照してください（Issue #1552）。定数スコアの `^=` は語彙の句のもので、統合 DSL はベクトルの句の後の `^=` を `InvalidArgument` で拒否します（Issue #580） | `^0.8` |

0.6.0 より前のバージョンでは、ベクトル句に `~` を付けていました（`content:~"cute kitten"`）。この記号はもう構文にありません。`VectorQueryParser` も統合パーサーも、値がクォートの外の `~` で始まるベクトル句を、記号を名指しするエラーで拒否します（Issue #1495）。`~` で始まるテキストはクォートで囲みます（`content:"~text"`）。

### Vector クエリの例

```text
# Single field (quoted text)
content:"cute kitten"

# Single field (unquoted text)
content:python

# With boost weight
content:"cute kitten"^0.8

# Multiple clauses
content:"cats" image:"dogs"^0.5

# Nested field name (dot notation)
metadata.embedding:"text"
```

### 複数句

複数の Vector 句はスペースで区切ります。すべての句が実行され、スコアは `score_mode`（デフォルト: `WeightedSum`）を使用して結合されます。

```text
content:"cats" image:"dogs"^0.5
```

この場合のスコア計算:

```text
score = similarity("cats", content) * 1.0
      + similarity("dogs", image)   * 0.5
```

Vector DSL には `AND`/`OR` 演算子はありません。Vector 検索は本質的にランキング操作であり、ウェイト（`^`）が各句の寄与度を制御します。

### スコアモード

| モード | 説明 |
| :--- | :--- |
| `WeightedSum`（デフォルト） | すべてのクエリ句にわたる（類似度 * ウェイト）の合計 |
| `MaxSim` | クエリ句間の最大類似度スコア |
| `LateInteraction` | 現在は `WeightedSum` と同じ。トークン単位の late interaction は [再採点](search/vector_search.md#late-interaction-による再採点rescore) で行う |

スコアモードは DSL 構文からは設定できません。Rust API を使用してオーバーライドします。

```rust
let mut request = parser.parse(r#"content:"cats" image:"dogs""#).await?;
request.score_mode = VectorScoreMode::MaxSim;
```

### Vector PEG 文法

完全な Vector 文法（[parser.pest](https://github.com/mosuka/laurus/blob/main/laurus/src/vector/query/parser.pest)）:

```pest
query          = { SOI ~ vector_clause+ ~ EOI }
vector_clause  = { field_prefix? ~ (quoted_text | plain_text) ~ boost? }
field_prefix   = { field_name ~ ":" }
field_name     = @{ (ASCII_ALPHA | "_") ~ (ASCII_ALPHANUMERIC | "_" | ".")* }
quoted_text    = ${ "\"" ~ inner_text ~ "\"" }
inner_text     = @{ ("\\" ~ ANY | !("\"") ~ ANY)* }
plain_text     = @{ (!(WHITESPACE | "\"" | "^") ~ ANY)+ }
boost          = { "^" ~ float_value }
float_value    = @{ ASCII_DIGIT+ ~ ("." ~ ASCII_DIGIT+)? }
```

## 統合（ハイブリッド）クエリ構文

`UnifiedQueryParser` を使用すると、単一のクエリ文字列内で Lexical 句と Vector 句を自由に混在させることができます。

```text
title:hello content:"cute kitten"^0.8
```

### 仕組み

1. **分割（Split）**: スキーマのフィールド型に基づいて、各句が Lexical か Vector かを判定する。ベクトルフィールドとして定義されたフィールド名を持つ句は Vector 句として抽出される。フィールド名全体が一致する必要があり、ベクトルフィールド `content` があっても `subcontent:x` や `my.content:x` は Lexical 句のままになる（Issue #1373）
2. **委譲（Delegate）**: Vector 部分は `VectorQueryParser` に、残りは `LexicalQueryParser` に渡される
3. **フュージョン（Fuse）**: Lexical と Vector の両方の結果が存在する場合、フュージョンアルゴリズムで結合される

### 曖昧性の解消

Vector 句と Lexical 句の区別は、スキーマのフィールド型に基づいて行われます。フィールド名がスキーマ上でベクトルフィールド（HNSW、Flat、IVF など）として定義されている場合、その句は Vector クエリとして扱われます。Lexical 構文の `~`（例: `roam~2`、`"hello world"~10`）はファジークエリや近接度クエリとして引き続き正しく解析されます。

### フュージョンアルゴリズム

クエリに Lexical 句と Vector 句の両方が含まれる場合、結果はフュージョンされます。

| アルゴリズム | 計算式 | 説明 |
| :--- | :--- | :--- |
| **RRF**（デフォルト） | `score = sum(1 / (k + rank))` | Reciprocal Rank Fusion。異なるスコア分布に対してロバスト。デフォルト k=60。 |
| **WeightedSum** | `score = lexical * a + vector * b` | 設定可能なウェイトによる線形結合。 |

> **注意**: フュージョンアルゴリズムは DSL 構文では指定できません。`UnifiedQueryParser` の構築時に `.with_fusion()` で設定します。デフォルトは RRF（k=60）です。コード例は[カスタムフュージョン](#カスタムフュージョン)を参照してください。

### ハイブリッド AND/OR セマンティクス（`+` プレフィックス）

デフォルトでは、ハイブリッドクエリは **union（OR）** を使用します。Lexical 結果または Vector 結果の**いずれか**に含まれるドキュメントが返されます。Vector 句に `+` プレフィックスを付けると **intersection（AND）** に切り替わり、**両方**の結果セットに存在するドキュメントのみが返されます。

| 構文 | モード | 動作 |
| :--- | :---: | :--- |
| `title:Rust content:"system process"` | OR（union） | Lexical クエリ**または** Vector クエリにマッチするドキュメントが返される |
| `title:Rust +content:"system process"` | AND（intersection） | Lexical と Vector の**両方**にマッチするドキュメントのみが返される |
| `+title:Rust +content:"system process"` | AND（intersection） | 両方の句が必須。Lexical フィールドの `+` は既存の required clause として処理される |

ルール:

- Vector 句に `+` プレフィックスが**ない**場合、フュージョンは Lexical と Vector の結果を **union（OR）** で結合します
- **1 つでも** Vector 句に `+` プレフィックスがある場合、フュージョンは **intersection（AND）** に切り替わり、Lexical と Vector の両方の結果セットに存在するドキュメントのみが返されます
- Lexical フィールドの `+`（例: `+title:Rust`）は、Lexical クエリパーサーによって *required clause*（必須句）として解釈されます。これは既存の Tantivy/Lucene スタイルの動作であり、それ自体ではハイブリッドフュージョンの intersection モードをトリガーしません
- Vector 句は禁止できません。Vector 句の前（`-content:"cats"`）や、Vector 句を含むグループの前（`NOT (title:Rust content:"cats")`）の `-` と `NOT` は、何も埋め込む前に `InvalidArgument`（HTTP 400）で拒否されます。Vector 検索はクエリに近いドキュメントを順に並べるもので、除外するものを持ちません。ドキュメントを除外するには、Lexical 句か filter を使います。以前はそのまま Vector 句を検索し、`-` や `NOT` は消えるか、後ろの Lexical 句に移っていました（Issue #1751）
- Lexical の文法が句として読むものだけが Vector 句です。`title:"cats content:cats"` のように、引用符で囲んだ Lexical のフレーズの中の `content:cats` は、フレーズの文字列です。以前は Vector 句として取り出していました（Issue #1751）

### 統合クエリの例

```text
# Lexical only — no fusion
title:hello AND body:world

# Vector only — no fusion
content:"cute kitten"

# Vector only — unquoted text
content:python

# Hybrid — fusion applied automatically (OR / union)
title:hello content:"cute kitten"

# Hybrid with AND / intersection — both result sets required
title:hello +content:"cute kitten"

# Hybrid with boolean operators
title:hello AND category:animal content:"cute kitten"^0.8

# Multiple vector clauses + lexical
category:animal content:"cats" image:"dogs"^0.5
```

## コード例

### DSL による Lexical 検索

```rust
use std::sync::Arc;
use laurus::analysis::analyzer::standard::StandardAnalyzer;
use laurus::lexical::LexicalQueryParser;

let analyzer = Arc::new(StandardAnalyzer::new()?);
let parser = LexicalQueryParser::new(analyzer)
    .with_default_field("title");

let query = parser.parse("title:hello AND body:world")?;
```

### DSL による Vector 検索

```rust
use std::sync::Arc;
use laurus::vector::query::VectorQueryParser;

let parser = VectorQueryParser::new(embedder)
    .with_default_field("content");

let request = parser.parse(r#"content:"cute kitten"^0.8"#).await?;
```

### 統合 DSL によるハイブリッド検索

```rust
// Engine がスキーマに合わせてパーサーを作ります
let unified = engine.unified_query_parser()?;

let request = unified.parse(
    r#"title:hello content:"cute kitten"^0.8"#
).await?;
// request.query  -> SearchQuery::Hybrid { lexical: ..., vector: ... }
// request.fusion_algorithm  -> Some(RRF)  — fusion algorithm
```

Engine が作るパーサーは、ベクトルフィールドに加えてスキーマのすべてのフィールドを知っているため、未知のフィールドへの句（`titl:hello` のような打ち間違い）はエラーになります。マルチベクトルフィールドへの句も拒否します。Engine を使わない場合は、上の 2 つのパーサーと、スキーマのベクトルフィールド名の集合からパーサーを作ります。

```rust
use std::collections::HashSet;
use laurus::UnifiedQueryParser;

let vector_fields = HashSet::from(["content".to_string()]);
let unified = UnifiedQueryParser::new(lexical_parser, vector_parser, vector_fields);
```

### カスタムフュージョン

```rust
use laurus::FusionAlgorithm;

let unified = engine.unified_query_parser()?
    .with_fusion(FusionAlgorithm::WeightedSum {
        lexical_weight: 0.3,
        vector_weight: 0.7,
    });
```
