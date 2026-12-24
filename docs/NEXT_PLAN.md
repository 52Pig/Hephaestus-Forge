# Hephaestus-Forge 鍚庣画瀹炴柦璁″垝

## 褰撳墠瀹氫綅

Hephaestus-Forge 璐熻矗鍔犺浇 `quant_etl` 鍙戝竷鐨勮��缁冩暟鎹�锛屽畬鎴愭ā鍨嬭��缁冿紝骞跺皢妯″瀷瀵煎嚭涓� ONNX 鍜� TensorRT Engine銆傚畠涓嶈礋璐ｅ師濮嬭�屾儏娓呮礂銆佹定鍋滀簨浠剁敓鎴愩�佸洖娴嬫垨 Atropos 鎺ㄧ悊銆�

The Forge training boundary is strict. `quant_etl` owns all raw-data parsing, minute-level aggregation, sector membership handling, corpus generation, manifest generation, and dataset acceptance. Forge only consumes an accepted corpus and manifest. Existing data-source scripts under `data/sources/` are legacy compatibility code and are not part of the Word2Vec pipeline.

## 宸插畬鎴�

- 涓夐」鐩�鑱岃矗杈圭晫宸插啓鍏ラ」鐩�鏂囨。銆�
- `quant_etl` 宸茬敓鎴� 2000鈥�2025 鐨� Word2Vec 鑱氬悎璇�鏂欍��
- 璁�缁冨叆鍙ｇ洰褰曠‘瀹氫负 `recall/word2vec_dataset/`銆�
- 鏈�鍦拌繍琛屼骇鐗╃粺涓�鏀惧湪 `output/`锛屼笉鎻愪氦鍒� Git銆�

## 绗�涓�闃舵�碉細璁�缁冩暟鎹�濂戠害

1. 鍦� Forge 澧炲姞 `recall/word2vec_dataset/loader.py`銆�
2. 璇诲彇 `word2vec_corpus.txt` 鍜� `manifest.json`銆�
3. 鏍￠獙鏁版嵁闆嗙増鏈�銆佹枃浠跺搱甯屻�佽�屾暟鍜� token 鏁般��
4. 灏嗘瘡琛岃偂绁ㄤ唬鐮佽В鏋愪负涓�涓� sentence锛屾嫆缁濈┖琛屻�侀潪娉曚唬鐮佸拰 manifest 涓嶄竴鑷寸殑鏁版嵁銆�
5. 杈撳嚭鍙�澶嶇幇鐨勮瘝琛ㄣ�佽��缁�/楠岃瘉鍒囧垎鍜屾暟鎹�瀹¤�℃姤鍛娿��

楠屾敹缁撴灉搴斿寘鍚�鏁版嵁闆� fingerprint銆佽瘝琛ㄥぇ灏忋�佸彞瀛愭暟銆乼oken 鏁板拰浣庨�� token 缁熻�°��

## 绗�浜岄樁娈碉細Word2Vec 鍩虹嚎

1. 瀹炵幇 `recall/word2vec_dataset/train.py`銆�
2. 鏀�鎸� skip-gram銆佽礋閲囨牱銆乣vector_size`銆乣window`銆乣min_count`銆乣epochs` 鍜岄殢鏈虹�嶅瓙閰嶇疆銆�
3. 榛樿�よ��缁冧笁缁勫熀绾匡紝`min_count=5`銆乣10`锛屽苟淇濈暀 ItemCF 鍏辩幇鍩虹嚎鐨勮緭鍏ユ帴鍙ｃ��
4. 淇濆瓨 checkpoint銆佽瘝琛ㄣ�佽��缁冮厤缃�鍜岃��缁冩姤鍛娿��
5. 鍦ㄦ姤鍛婁腑璁板綍鏁版嵁闆� fingerprint锛岀�佹�㈣劚绂� manifest 璁�缁冦��

## 绗�涓夐樁娈碉細妯″瀷璇勪及

1. 浣跨敤鎸夋椂闂村垏鍒嗙殑楠岃瘉闆嗭紝閬垮厤闅忔満鍒囧垎閫犳垚鏈�鏉ヤ俊鎭�娉勬紡銆�
2. 姣旇緝 Word2Vec 涓� ItemCF 鐨勭浉浼艰偂绁ㄧ粨鏋溿��
3. 妫�鏌ヤ笉鍚岄殢鏈虹�嶅瓙涓嬬殑杩戦偦绋冲畾鎬с��
4. 璇勪及鏈�鏉ヤ氦鏄撴棩鍏卞悓娑ㄥ仠銆佽�屼笟鍐呭懡涓�鐜囧拰鍊欓�夎�嗙洊鐜囥��
5. 璁板綍浣庨�戣偂绁ㄣ�佽�屼笟鍙樺寲鍜屾棭鏈熸暟鎹�瑕嗙洊涓嶈冻瀵圭粨鏋滅殑褰卞搷銆�

## 绗�鍥涢樁娈碉細ONNX 涓� TensorRT 瀵煎嚭

1. 鍥哄畾鎺ㄧ悊杈撳叆杈撳嚭 schema銆�
2. 瀵煎嚭 ONNX锛屽苟鎵ц�� CPU 鏁板�间竴鑷存�ф��鏌ャ��
3. 鏋勫缓 TensorRT Engine锛岃�板綍 CUDA銆乀ensorRT銆丱NNX銆佽�惧�囧拰鏋勫缓閰嶇疆銆�
4. 鍙戝竷妯″瀷娓呭崟锛屽寘鍚�妯″瀷 fingerprint銆佽��缁冩暟鎹� fingerprint銆佽瘝琛ㄧ増鏈�鍜屽�煎嚭鏍￠獙缁撴灉銆�

## 绗�浜旈樁娈碉細Atropos 浜ゆ帴

Forge 浜や粯锛�

```text
checkpoint/
model.onnx
model.engine
model_manifest.json
training_report.json
```

Atropos 鍙�璇诲彇 Engine 鍜屽彂甯冩竻鍗曘�侫tropos 璐熻矗鎺ㄧ悊銆佸�欓�夌敓鎴愬拰鍥炴祴銆備换浣� fingerprint 鎴� schema 鏍￠獙澶辫触閮介樆姝㈠姞杞姐��

## 鏆傚仠鏉′欢

- `quant_etl` manifest 鏃犳硶鏍￠獙銆�
- 璁�缁� corpus 涓� manifest 琛屾暟涓嶄竴鑷淬��
- 璇嶈〃鎴� checkpoint 鏈�璁板綍鏁版嵁闆� fingerprint銆�
- ONNX 涓庡師妯″瀷鏁板�艰��宸�瓒呰繃閰嶇疆闃堝�笺��
- Engine 鏃犳硶澶嶇幇鍥哄畾杈撳叆杈撳嚭 schema銆�

## 褰撳墠涓嬩竴姝�

鍏堝疄鐜版暟鎹� loader 鍜屽�¤�℃姤鍛婏紝鍐嶅疄鐜� Word2Vec 鍩虹嚎璁�缁冦�傚畬鎴愬熀绾垮拰鏃堕棿澶栬瘎浼板悗锛屾墠鍐冲畾鏄�鍚﹁繘鍏� ONNX銆乀ensorRT 鍜� Atropos 闆嗘垚銆�
