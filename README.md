# Hephaestus-Forge

The repository layout is intentionally compact. Public model components live in api/, business-side training code lives in src/, configuration lives in config/, operational entry points live in scripts/, tests live in tests/, and shared helpers live in utils/. See docs/ARCHITECTURE.md.

## Current project boundary

Hephaestus-Forge loads accepted datasets produced by `quant_etl`, trains and evaluates models, and exports ONNX and TensorRT Engine artifacts for `Atropos`. Raw-data ETL, minute-level aggregation, sector membership processing, corpus generation, and backtest report generation belong to the other projects. See [docs/REPOSITORY_MAP.md](docs/REPOSITORY_MAP.md) and [docs/PROJECT_BOUNDARIES.md](docs/PROJECT_BOUNDARIES.md).

> 褰撳墠椤圭洰鍙�缁存姢鍙�澶嶇敤鐨勬ā鍨嬭��缁冨簳搴с�傚巻鍙� Top10 鎺㈢储鏈�褰㈡垚鏈夋晥绛栫暐锛岀浉鍏充唬鐮併�佷笓灞炰骇鐗╁拰娲诲姩璁�缁冨叆鍙ｅ凡鍒犻櫎锛涗笉瑕佷緷璧栨棫鐨� Top10 璺�寰勩��

## 褰撳墠鐩�褰曠害瀹�

椤圭洰閲囩敤鈥滄簮鐮併�侀厤缃�銆佸疄楠屻�佷骇鐗┾�濆洓绫昏竟鐣岋細

```text
Hephaestus-Forge/
|- data/ (鍚� sources/) models/ training/       # 鍏�鍏辫��缁冨熀纭�鑳藉姏
|- recall/                                      # 鍙�鍥炴ā鍨嬫柟鍚�
|- rank/                                     # 鎺掑簭妯″瀷鏂瑰悜锛圱op10 灞炰簬姝ゅ�勶級
|- position_manage/                         # 鎸佷粨閲忕�＄悊妯″瀷鏂瑰悜
|- evaluation/ inference/                       # 鍏�鍏辫瘎浼颁笌鎺ㄧ悊杈圭晫
|- configs/ experiments/ docs/ tests/          # 閰嶇疆銆佸疄楠屽叆鍙ｃ�佹枃妗ｃ�佹祴璇�
|- output/                                    # 鎸夎��缁冪敓鍛藉懆鏈熺�＄悊鐨勮繍琛屼骇鐗�
|- archive/                                    # 宸插喕缁撳巻鍙插疄鐜�
```

杩愯�屼骇鐢熺殑鏂囦欢缁熶竴鍐欏叆 `output/<涓氬姟鍩�>/<杩愯�岄樁娈�>/<浜х墿绫诲瀷>/<妯″瀷鏃�>/<妯″瀷鐗堟湰>/<run_id>/`銆備笟鍔″煙鍙�鏈� `recall/`銆乣rank/`銆乣position_manage/`锛涜繍琛岄樁娈典负 `training/`銆乣inference/`銆乣evaluation/`锛屽垎鍒�淇濆瓨鏉冮噸銆佹帹鐞嗙粨鏋滃拰璇勪及鎶ュ憡锛屽苟鍦ㄩ樁娈靛唴鎸� `logs/`銆乣cache/` 鍒嗙被銆俙model_family` 琛ㄧず妯″瀷鏃忥紝`model_version` 琛ㄧず鍙�澶嶇幇瀹為獙鐗堟湰锛宍run_id` 琛ㄧず鍚屼竴鐗堟湰鐨勪竴娆¤繍琛屻�傜増鏈�閫氳繃閰嶇疆鍜屾敞鍐岃〃琛ㄨ揪锛屼笉澶嶅埗 `model_v1.py`銆乣model_v2.py`锛涘叕鍏辩粍浠舵斁鍦� `api/models/`锛岃��缁冪洰鏍囨斁鍦� `api/losses/`銆傛棤娉曞綊灞炰笟鍔″煙鐨勬暟鎹�瀹¤�″拰妗嗘灦杩愯�屼俊鎭�鏀惧湪 `output/framework/`銆�

椤圭洰鍙�淇濈暀涓変釜涓氬姟鐮旂┒鏂瑰悜锛�

1. `recall/`锛氫粠鍏ㄥ競鍦烘垨鍊欓�夋睜鐢熸垚鍙�鎺掑簭鍊欓�夐泦銆�
2. `rank/`锛氬�瑰�欓�夐泦寤烘ā銆佽��缁冩帓搴忕洰鏍囧苟杈撳嚭鎺掑簭缁撴灉銆�
3. `position_manage/`锛氭牴鎹�棰勬祴淇″彿銆佹寔浠撶姸鎬佸拰绾︽潫杈撳嚭鐩�鏍囨寔浠撴垨浠撲綅璋冩暣銆�

`data/`銆乣models/`銆乣training/`銆乣evaluation/`銆乣inference/` 鏄�涓変釜鐮旂┒鏂瑰悜鍏变韩鐨勫熀纭�灞傦紝涓嶆柊澧炵��鍥涘�椾笟鍔＄洰褰曘��

Hephaestus-Forge 鏄�涓�涓�缁煎悎鎬ч噺鍖栦氦鏄撴�嗘灦锛屽叾璁捐�＄伒鎰熸潵婧愪簬甯岃厞绁炶瘽涓�鐨勭伀绁炪�侀敾閫犱箣绁炶但鑿叉柉鎵樻柉鍙婂叾绮炬箾宸ヨ壓銆傛湰椤圭洰鎻愪緵瀹屾暣鐨勫伐鍏烽泦锛岄�氳繃绯荤粺鍖栫殑鏁版嵁澶勭悊銆佺壒寰佸伐绋嬪拰妯″瀷寮�鍙戯紝閿婚�犵ǔ鍋ョ殑浜ゆ槗妯″瀷銆�

璧�鑿叉柉鎵樻柉鏄�鐏�涓庨敾閫犱箣绁烇紝涓轰紬绁炴墦閫犵簿鑹�鐨勬�﹀櫒鍜屽伐鍏枫��

---

## 鐩�褰曠粨鏋�

```
Hephaestus-Forge/
鈹溾攢鈹� recall/                             # 鍙�鍥炴ā鍨嬪拰鍊欓�夐泦鎺㈢储
鈹�   鈹溾攢鈹� data/              # 鏁版嵁澶勭悊灞�
鈹�   鈹�   鈹溾攢鈹� local_sector_loader.py       # 鏈�鍦版澘鍧楁暟鎹�鍔犺浇鍣�锛堟柊锛�
鈹�   鈹�   鈹溾攢鈹� feature_builder_v2.py        # 鐗瑰緛鏋勫缓鍣� v2锛堟柊锛�
鈹�   鈹�   鈹溾攢鈹� preprocess_to_binary_topk_v2.py  # 棰勫�勭悊鑴氭湰 v2锛堟柊锛�
鈹�   鈹�   鈹溾攢鈹� feature_builder.py           # 鐗瑰緛鏋勫缓鍣�锛堟棫鐗堬紝鍙傝�冿級
鈹�   鈹�   鈹溾攢鈹� market_data_utils.py         # 琛屾儏鏁版嵁宸ュ叿
鈹�   鈹�   鈹溾攢鈹� stock_id_encoder.py          # 鑲＄エ浠ｇ爜缂栫爜鍣�
鈹�   鈹�   鈹斺攢鈹� text_embedding_cache.py      # 鏂囨湰 embedding 缂撳瓨
鈹�   鈹溾攢鈹� models/            # 妯″瀷灞�
鈹�   鈹�   鈹溾攢鈹� dual_tower_v6.py            # 鍙屽�旀ā鍨� v6锛堝悓妯℃�� attention + hit-bias锛�
鈹�   鈹�   鈹溾攢鈹� dual_tower_v5.py            # 鍙屽�旀ā鍨� v5锛堝弬鑰冿級
鈹�   鈹�   鈹斺攢鈹� text_adapter.py             # 鏂囨湰鐗瑰緛閫傞厤鍣�
鈹�   鈹溾攢鈹� training/          # 璁�缁冩ā鍧�
鈹�   鈹�   鈹溾攢鈹� train_dual_tower_v6.py      # v6 璁�缁冭剼鏈�
鈹�   鈹�   鈹溾攢鈹� diagnose_sector_strength_cache.py  # 鏁版嵁璇婃柇鑴氭湰
鈹�   鈹�   鈹斺攢鈹� INVESTIGATION_SUMMARY_theme_identical.md  # 闂�棰樿皟鏌ユ姤鍛�
鈹�   鈹斺攢鈹� config.py          # 閰嶇疆绠＄悊
鈹溾攢鈹� data/                  # 閫氱敤鏁版嵁澶勭悊灞�
鈹�   鈹溾攢鈹� data_loader.py
鈹�   鈹溾攢鈹� data_preprocessor.py
鈹�   鈹斺攢鈹� market_feature_generator.py
鈹溾攢鈹� models/                # 閫氱敤妯″瀷灞�
鈹�   鈹溾攢鈹� model_manager.py 
鈹�   鈹溾攢鈹� multi_target_predictor.py
鈹�   鈹斺攢鈹� portfolio_optimizer.py
鈹溾攢鈹� training/              # 閫氱敤璁�缁冩ā鍧�
鈹�   鈹溾攢鈹� joint_trainer.py 
鈹�   鈹溾攢鈹� ppo_trainer.py
鈹�   鈹斺攢鈹� predictor_trainer.py
鈹溾攢鈹� inference/             # 鎺ㄧ悊妯″潡
鈹�   鈹溾攢鈹� predictor_inference.py 
鈹�   鈹斺攢鈹� portfolio_inference.py
鈹斺攢鈹� config.yaml            # 妯″瀷璁�缁冮厤缃�鏂囦欢
```

---

## Top-10 Ranker 鍙屽�旀ā鍨�

鍘嗗彶 Top10 鍙屽�旀帰绱㈠凡鍒犻櫎锛屾湭褰㈡垚鏈夋晥绛栫暐锛涚浉鍏� checkpoint 鍜岃繍琛屼骇鐗╀篃宸叉竻鐞嗐��

璇ユ枃妗ｅ寘鍚�:
- 璁�缁冩牱鏈�鎻愬彇娴佺▼ (浠庡師濮嬫暟鎹�鍒拌��缁冩牱鏈�鐨勫畬鏁磋繃绋�)
- 瀹屾暣鐗瑰緛鍒楄〃 (宸﹀��/鍙冲��/鏃ユ湡涓婁笅鏂�, 鍏� 50+ 缁寸壒寰�)
- 鐗瑰緛鎻愬彇鏂规硶 (鏉垮潡寮哄害/浠烽噺鏂滅巼/鍔ㄩ噺/鎶�鏈�鎸囨爣/鏂囨湰 embedding 绛�)
- 鐗瑰緛澶勭悊娴佺▼ (鏁版嵁娴佸浘/缂哄け鍊煎�勭悊/褰掍竴鍖栫瓥鐣�)
- 璇︾粏缃戠粶鏋舵瀯 (鍙屽�旂粨鏋�/attention 鏈哄埗/GRU 缂栫爜/铻嶅悎灞�, 鍚�浠ｇ爜绀轰緥)
- 璁�缁冪洰鏍囪�捐�� (GRPO listwise loss/瓒呭弬鏁�/璇勪及鎸囨爣)
- 鎵�鏈夐棶棰樹笌瑙ｅ喅鏂规�� (industry_emb 鍏ㄩ浂/theme_emb 鐩稿悓/鏁版嵁婧愪慨澶�/v5 collapse 闂�棰�)

### 妯″瀷鏋舵瀯婕旇繘

#### v6 妯″瀷锛堟渶鏂扮増锛�2026-08锛�

**鏍稿績鏀硅繘**锛歋ame-modality attention + Hit-bias 鏈哄埗

- **闂�棰�**锛歷5 妯″瀷鐨� overlap ratio 楂樿揪 18.3x锛堥�勬祴 top-10 涓庣湡瀹� top-10 鐨勯噸鍙犺偂绁ㄦ暟杩滆秴闅忔満鍩哄噯锛�
- **鍘熷洜鍒嗘瀽**锛�
  - Stock_id embedding锛氫笉鍚岃偂绁ㄧ殑 embedding 姝ｄ氦锛宷uery 鍙�鑳藉尮閰嶅埌瀹屽叏鐩稿悓鐨� key锛堣繃搴︿緷璧栫簿纭�鍖归厤锛�
  - Name/Theme embedding锛欱ERT 鏂囨湰鍚戦噺鍦ㄤ笉鍚岃偂绁ㄩ棿楂樺害鐩镐技锛屽�艰嚧 attention 鏉冮噸鎺ヨ繎鍧囧寑鍒嗗竷锛堜俊鍙烽��鍖栵級
- **瑙ｅ喅鏂规��**锛�
  1. **Same-modality attention**锛歈uery 鍜� Key 鍏变韩鍚屼竴涓� embedding 妯″潡锛岀簿纭�鍖归厤鍦ㄧ粨鏋勪笂寰楀埌楂� attention
  2. **Hit-bias**锛氭墜鍐欏�氬ご attention锛屽湪鍊欓�夎偂绁ㄦ伆濂芥槸鐑�闂ㄨ偂绁ㄦ椂缁� softmax logits 鍔犲彲瀛︿範鍋忕疆
  3. **鍒嗘敮鐙�绔�**锛歋tock_id / Name / Theme 涓変釜鍒嗘敮鍚勮嚜鐙�绔嬭�＄畻 attention锛屼簰涓嶅共鎵�

- **楠岃瘉缁撴灉**锛堝熀浜� v5 鏁版嵁锛宨ndustry_emb 鍏ㄩ浂锛夛細
  - Stock_id 鍒嗘敮锛歨it/non-hit 鏉冮噸姣� 50.4x锛堝己鐑堝亸濂界簿纭�鍖归厤锛夆湏
  - Name 鍒嗘敮锛氱浉瀵规柟宸�浠� v5 鐨� 0.000124 鎻愬崌鍒� 0.349锛堜俊鍙锋樉钁楀�炲己锛夆湏
  - Overlap ratio锛氫粠 v5 鐨� 18.3x 闄嶄綆鍒� 13.9x锛堟敼杩� 24%锛夆湏

**鏂囦欢**锛�
- `recall/top10_exploration/models/dual_tower_v6.py`
- `recall/top10_exploration/training/train_dual_tower_v6.py`

#### v5 妯″瀷锛堝弬鑰冿級

**鏋舵瀯**锛氬乏濉旓紙甯傚満鐑�搴︼級 + 鍙冲�旓紙鍊欓�夎偂绁�锛夛紝閫氳繃 attention 璁＄畻鍖归厤鍒嗘暟

**闂�棰�**锛�
- Overlap ratio 楂樿揪 18.3x锛堥�勬祴杩囧害闆嗕腑鍦ㄥ皯鏁拌偂绁�锛�
- Stock_id embedding 杩囧害渚濊禆绮剧‘鍖归厤
- Name/Theme embedding 淇″彿閫�鍖栵紙attention 鏉冮噸鎺ヨ繎鍧囧寑锛�

**鏂囦欢**锛�
- `recall/top10_exploration/models/dual_tower_v5.py`

---

### 鏁版嵁鍔犺浇淇�澶嶏紙2026-08锛�

#### 闂�棰樿儗鏅�

鍦� v6 妯″瀷楠岃瘉鏃跺彂鐜伴�勫�勭悊鏁版嵁瀛樺湪闂�棰橈細
1. **Industry embedding 鍏ㄩ浂**锛氭墍鏈� period 鐨� industry_emb 閮芥槸闆跺悜閲�
2. **Theme embedding 璺� period 瀹屽叏鐩稿悓**锛氭墍鏈� 7 涓� lookback period 鐨勫�煎畬鍏ㄤ竴鑷�

#### 鏍规湰鍘熷洜

**Industry embedding 鍏ㄩ浂**锛�
- 鏃х増浠ｇ爜浣跨敤 `xtdata.get_sector_list()` 鑾峰彇鏉垮潡鍒楄〃
- 閰嶇疆鏂囦欢涓�鐨勮�屼笟鍓嶇紑锛�"璇佺洃浼氳�屼笟"銆�"鐢宠瘉琛屼笟"锛変笌瀹為檯鍓嶇紑锛�"SW2"銆�"CSRC"锛変笉鍖归厤
- 绛涢�夊悗寰楀埌绌哄垪琛�锛宼op_industries() 杩斿洖 []锛屾墍鏈� slot 濉�鍏呴浂鍚戦噺

**Theme embedding 瀹屽叏鐩稿悓**锛�
- 浠ｇ爜閫昏緫姝ｇ‘锛堝凡閫氳繃妯℃嫙娴嬭瘯楠岃瘉锛�
- 楠岃瘉闆嗗墠鍑犲ぉ锛�2025骞�1鏈堝垵锛夋槸鏂板勾绗�涓�鍛�锛屽競鍦鸿�屼负鐗规畩
- 涓嶅悓鍥炵湅绐楀彛涓嬬殑鏉垮潡寮哄害鎺掑簭鎭板ソ瀹屽叏鐩稿悓锛堝競鍦烘暟鎹�鐗规�э紝闈炰唬鐮侀棶棰橈級

璇﹁�侊細`recall/top10_exploration/training/INVESTIGATION_SUMMARY_theme_identical.md`

#### 淇�澶嶆柟妗�

**鏍稿績鎬濊矾**锛�
- **鏉垮潡鎴愬憳鍒楄〃**锛氫粠鏈�鍦版枃浠惰�诲彇锛堜笉渚濊禆 xtdata.get_sector_list()锛�
- **鏉垮潡寮哄害璁＄畻**锛氫粛鐢� xtdata 鑾峰彇琛屾儏鏁版嵁锛堥渶瑕� QMT锛屼絾杩欐槸鍚堢悊鐨勶級
- **鍙冲�斾釜鑲＄壒寰�**锛氫粠鏈�鍦版枃浠惰�诲彇琛屼笟/棰樻潗褰掑睘

**鏁版嵁婧愬彉鏇�**锛�

| 鏁版嵁绫诲瀷 | 鏃х増 | 鏂扮増 |
|---------|------|------|
| 琛屼笟鏉垮潡鎴愬憳 | xtdata.get_sector_list() | D:/tool/dataset/stock_pools.json (xt_bk 瀛楁��) |
| 棰樻潗鏉垮潡鎴愬憳 | xtdata.get_sector_list() | D:/tool/dataset/kpl_all_sector_stocks_details.csv |
| 鍙冲�斾釜鑲¤�屼笟 | xtdata.get_sector_list() | 鍚岃�屼笟鏉垮潡鏁版嵁婧� |
| 鍙冲�斾釜鑲￠�樻潗 | KplThemeLoader (鏈�鍦癈SV) | 鍚岄�樻潗鏉垮潡鏁版嵁婧� |
| 琛屾儏鏁版嵁 | xtdata (QMT) | xtdata (QMT锛屾湭鍙樻洿) |

**琛屼笟鏉垮潡璇嗗埆瑙勫垯**锛�
- 浠� stock_pools.json 鐨� `xt_bk` 瀛楁�电瓫閫�
- **SW2 寮�澶�**锛氱敵涓囦簩绾ц�屼笟锛堝�� SW2缁煎悎銆丼W2缁煎悎閲戣瀺锛�
- **CSRC 寮�澶�**锛氳瘉鐩戜細琛屼笟鍒嗙被锛堝�� CSRC1閲戣瀺淇濋櫓鍜屽叾浠栭噾铻嶆椿鍔ㄣ�丆SRC2閲戣瀺涓氾級

**棰樻潗鏁版嵁鏍煎紡淇�澶�**锛�
- KPL CSV 涓�鑲＄エ浠ｇ爜鏄�娴�鐐规暟锛�603986.0锛�
- 杞�鎹�涓� 6 浣嶅瓧绗︿覆鏍煎紡锛�603986锛�

#### 瀹炵幇

**1. LocalSectorLoader**锛坄recall/top10_exploration/data/local_sector_loader.py`锛�

鏂板�炴ā鍧楋紝璐熻矗浠庢湰鍦版枃浠跺姞杞芥澘鍧楁暟鎹�锛�

```python
class LocalSectorLoader:
    def __init__(self, 
                 stock_pools_json_path="D:/tool/dataset/stock_pools.json",
                 kpl_csv_path="D:/tool/dataset/kpl_all_sector_stocks_details.csv")
    
    # 鍙冲�旀帴鍙ｏ細鑾峰彇涓�鑲＄殑琛屼笟/棰樻潗鍒楄〃锛堟壘涓嶅埌杩斿洖 None锛�
    def get_stock_industries(self, stock_code: str) -> Optional[List[str]]
    def get_stock_themes(self, stock_code: str) -> Optional[List[str]]
    
    # 宸﹀�旀帴鍙ｏ細璁＄畻澶氬懆鏈熸澘鍧楀己搴�
    def compute_multi_period_strength(
        self, trade_date: str, 
        lookback_days_list: List[int],
        sector_type: str = "industry"  # "industry" or "theme"
    ) -> Dict[int, DailySectorStrength]
```

**娴嬭瘯缁撴灉**锛�
- 鎴愬姛鍔犺浇 361 涓�琛屼笟鏉垮潡锛圫W2: 262涓�锛孋SRC: 99涓�锛�
- 鎴愬姛鍔犺浇 238 涓�棰樻潗鏉垮潡
- 瑕嗙洊 3,642 鍙�鑲＄エ锛堣�屼笟鏁版嵁锛夛紝4,158 鍙�鑲＄エ锛堥�樻潗鏁版嵁锛�
- 骞冲潎姣忓彧鑲＄エ 4 涓�琛屼笟锛�3.44 涓�棰樻潗

**2. FeatureBuilderV2**锛坄recall/top10_exploration/data/feature_builder_v2.py`锛�

鏇挎崲 FeatureBuilder锛屼娇鐢� LocalSectorLoader锛�

```python
class FeatureBuilderV2:
    def __init__(self):
        self.sector_loader = LocalSectorLoader()  # 鏇挎崲 SectorStrengthRanker
    
    def build_left_tower(self, trade_date: str, universe: List[str]) -> LeftTowerFeatures:
        # 鍒嗗埆璁＄畻琛屼笟鍜岄�樻潗鐨勫�氬懆鏈熷己搴�
        multi_period_industry = self.sector_loader.compute_multi_period_strength(
            trade_date, periods, sector_type="industry"
        )
        multi_period_theme = self.sector_loader.compute_multi_period_strength(
            trade_date, periods, sector_type="theme"
        )
    
    def build_right_tower_batch(self, trade_date: str, stock_codes: List[str]) -> List[RightTowerFeatures]:
        for code in stock_codes:
            # 浠� LocalSectorLoader 鑾峰彇涓�鑲＄殑琛屼笟/棰樻潗
            industries = self.sector_loader.get_stock_industries(code)
            themes = self.sector_loader.get_stock_themes(code)
            # 鎵句笉鍒版椂杩斿洖 None锛屼笂灞傜粰榛樿�ゅ悜閲�
```

**鎺ュ彛鍏煎�规��**锛�
- build_left_tower / build_right_tower_batch / build_date_ctx 鎺ュ彛涓庢棫鐗堝畬鍏ㄧ浉鍚�
- 杈撳嚭鐨勬暟鎹�缁撴瀯锛圠eftTowerFeatures / RightTowerFeatures锛変笌鏃х増瀹屽叏鐩稿悓
- 澶嶇敤 to_left_tower_arrays / to_right_tower_arrays锛堟潵鑷� feature_builder.py锛�

**3. preprocess_to_binary_topk_v2.py**锛坄recall/top10_exploration/data/preprocess_to_binary_topk_v2.py`锛�

浣跨敤 FeatureBuilderV2 鐨勯�勫�勭悊鑴氭湰锛�

```python
from recall.top10_exploration.data.feature_builder_v2 import FeatureBuilderV2

builder = FeatureBuilderV2()
left_features = builder.build_left_tower(trade_date, universe)
right_features = builder.build_right_tower_batch(trade_date, stock_codes)
# 杈撳嚭 .npy 鏂囦欢锛屾牸寮忎笌鏃х増瀹屽叏鐩稿悓
```

**杈撳嚭鏍煎紡鍏煎�规��**锛�
- 浜岃繘鍒剁紦瀛樼洰褰曠粨鏋勪笌鏃х増瀹屽叏鐩稿悓
- .npy 鏂囦欢鏍煎紡涓庢棫鐗堝畬鍏ㄧ浉鍚�
- dataset.py / 璁�缁冭剼鏈�鏃犻渶淇�鏀�

#### 楠岃瘉缁撴灉

**鏃� QMT 鐜�澧冧笅鐨勯獙璇�**锛堝凡閫氳繃锛夛細

1. **鏉垮潡鎴愬憳鏁版嵁鍔犺浇** 鉁�
   - 鍔犺浇 361 涓�琛屼笟鏉垮潡锛�238 涓�棰樻潗鏉垮潡
   - SW2/CSRC 鍓嶇紑璇嗗埆 100% 姝ｇ‘锛堟棤鍏朵粬鍓嶇紑锛�

2. **涓�鑲¤�屼笟/棰樻潗鏌ヨ��** 鉁�
   ```
   600519锛堣吹宸炶寘鍙帮級锛�
     琛屼笟: ['SW2鐧介厭', 'SW2鐧介厭鍙婃潈', 'CSRC1鍒堕�犱笟', 'CSRC2閰掋�侀ギ鏂欏拰绮惧埗鑼跺埗閫犱笟']
     棰樻潗: ['娌�璇丄50鎴愬垎鑲�', '铻嶈祫铻嶅埜鏍囩殑']
   
   000001锛堝钩瀹夐摱琛岋級锛�
     琛屼笟: ['SW2鑲′唤鍒堕摱琛�', 'SW2鑲′唤鍒堕摱琛屽強鏉�', 'CSRC1閲戣瀺涓�', 'CSRC2璐у竵閲戣瀺鏈嶅姟']
     棰樻潗: ['绉戞妧閲戣瀺']
   
   300750锛堝畞寰锋椂浠ｏ級锛�
     琛屼笟: None锛坰tock_pools.json 涓�娌℃湁璇ヨ偂绁�锛�
     棰樻潗: ['鏅鸿兘姹借溅', '鏅鸿兘椹鹃┒', '鍔ㄦ�佽皟鏁存�傚康', ...]锛堝叡8涓�锛�
   ```

3. **FeatureBuilderV2 瀹炰緥鍖�** 鉁�
   - 鎴愬姛鍒涘缓瀹炰緥锛宻ector_loader 绫诲瀷姝ｇ‘

4. **preprocess_to_binary_topk_v2 瀵煎叆** 鉁�
   - 鎵�鏈変緷璧栨ā鍧楁�ｅ父瀵煎叆

**閫昏緫鎺ㄧ悊楠岃瘉**锛圛ndustry embedding 鍏ㄩ浂闂�棰樺凡淇�澶嶏級锛�

1. 鏂扮増纭�缂栫爜浣跨敤 "SW2" 鍜� "CSRC" 鍓嶇紑 鉁�
2. 浠庢湰鍦版枃浠� stock_pools.json 璇诲彇锛堜笉渚濊禆 xtdata锛� 鉁�
3. 娴嬭瘯楠岃瘉锛氭垚鍔熻瘑鍒� 361 涓�琛屼笟鏉垮潡 鉁�
4. 娴嬭瘯楠岃瘉锛氫釜鑲℃煡璇㈣繑鍥炴�ｇ‘鐨勮�屼笟鍒楄〃 鉁�
5. FeatureBuilderV2.build_left_tower() 浼氳皟鐢� compute_multi_period_strength(sector_type="industry") 鉁�
6. 鍙�瑕佽�屾儏鏁版嵁鍙�鐢�锛圦MT锛夛紝top_industries(5) 灏变細杩斿洖闈炵┖鍒楄〃
7. to_left_tower_arrays() 浼氬皢杩欎簺琛屼笟鍚嶇О杞�涓洪潪闆� embedding

**缁撹��**锛氭柊鐗堜唬鐮佷粠閫昏緫涓婂凡淇�澶� industry embedding 鍏ㄩ浂闂�棰樸��

璇﹁�侊細
- `recall/top10_exploration/data/DATA_LOADING_FIX_SUMMARY.md`锛堜慨澶嶆�荤粨锛�
- `recall/top10_exploration/data/VERIFICATION_WITHOUT_QMT.md`锛堟棤 QMT 鐜�澧冮獙璇侊級
- `recall/top10_exploration/data/INTEGRATION_GUIDE_v2.md`锛堥泦鎴愭寚鍗楋級

#### 浣跨敤鏂规硶

**棰勫�勭悊楠岃瘉闆嗭紙娴嬭瘯鐢�锛岄渶瑕� QMT 鐜�澧冿級**锛�

```bash
cd /d/tool/pycharm_workspace/Hephaestus-Forge

# 鍙�澶勭悊楠岃瘉闆嗗墠 3 澶╋紙蹇�閫熼獙璇侊級
python -c "
from recall.top10_exploration.config import get_top10_config
cfg = get_top10_config()
dates = cfg.dates.val_dates[:3]
with open('val_dates_test.txt', 'w') as f:
    for d in dates:
        f.write(d + '\n')
"

python -m recall.top10_exploration.data.preprocess_to_binary_topk_v2 val_dates_test.txt
```

**棰勫�勭悊瀹屾暣鏁版嵁闆嗭紙闇�瑕� QMT 鐜�澧冿級**锛�

```bash
# 璁�缁冮泦
python -m recall.top10_exploration.data.preprocess_to_binary_topk_v2

# 楠岃瘉闆嗭紙鍒涘缓鏃ユ湡鏂囦欢锛�
python -c "
from recall.top10_exploration.config import get_top10_config
cfg = get_top10_config()
with open('val_dates_all.txt', 'w') as f:
    for d in cfg.dates.val_dates:
        f.write(d + '\n')
"
python -m recall.top10_exploration.data.preprocess_to_binary_topk_v2 val_dates_all.txt
```

**楠岃瘉棰勫�勭悊缁撴灉**锛�

```bash
# 浣跨敤璇婃柇鑴氭湰妫�鏌ユ柊鏁版嵁
python -m recall.top10_exploration.training.diagnose_sector_strength_cache

# 棰勬湡缁撴灉锛�
# - industry_emb 涓嶅啀鍏ㄩ浂锛堝�傛灉琛屾儏鏁版嵁鍙�鐢�锛�
# - theme_emb 鍙�鑳戒粛鐒惰法 period 鐩稿悓锛堝競鍦烘暟鎹�鐗规�э級
```

#### 鐩稿叧鏂囦欢

**鏂板�炴枃浠�**锛�
- `recall/top10_exploration/data/local_sector_loader.py`锛堟湰鍦版澘鍧楁暟鎹�鍔犺浇鍣�锛�
- `recall/top10_exploration/data/feature_builder_v2.py`锛堜娇鐢� LocalSectorLoader 鐨勭壒寰佹瀯寤哄櫒锛�
- `recall/top10_exploration/data/preprocess_to_binary_topk_v2.py`锛堜娇鐢� FeatureBuilderV2 鐨勯�勫�勭悊鑴氭湰锛�
- `recall/top10_exploration/data/test_local_sector_loader_only.py`锛堟祴璇曡剼鏈�锛屼笉闇�瑕� QMT锛�
- `recall/top10_exploration/data/test_feature_builder_v2.py`锛堟祴璇曡剼鏈�锛岄渶瑕� QMT锛�
- `recall/top10_exploration/data/test_preprocess_v2_minimal.py`锛堟渶灏忓寲娴嬭瘯鑴氭湰锛�
- `recall/top10_exploration/data/INTEGRATION_GUIDE_v2.md`锛堥泦鎴愭寚鍗楋級
- `recall/top10_exploration/data/DATA_LOADING_FIX_SUMMARY.md`锛堜慨澶嶆�荤粨锛�
- `recall/top10_exploration/data/VERIFICATION_WITHOUT_QMT.md`锛堟棤 QMT 鐜�澧冮獙璇佹姤鍛婏級

**鍙傝�冩枃浠�**锛堝彧璇伙級锛�
- `recall/top10_exploration/data/feature_builder.py`锛堟棫鐗堢壒寰佹瀯寤哄櫒锛�
- `recall/top10_exploration/data/sector_strength.py`锛堟棫鐗堟澘鍧楀己搴﹁�＄畻锛�
- `recall/top10_exploration/data/preprocess_to_binary_topk.py`锛堟棫鐗堥�勫�勭悊鑴氭湰锛�
- `recall/top10_exploration/training/INVESTIGATION_SUMMARY_theme_identical.md`锛堥棶棰樿皟鏌ユ姤鍛婏級

---

## 閫氱敤璁�缁冨拰鎺ㄧ悊

### 鍐呭瓨鍗犵敤娴嬭瘯

```bash
# 1. 杩愯�岃交閲忕骇璁�缁冿紙娴嬭瘯锛�
python train_lightweight.py

# 2. 濡傛灉鎴愬姛锛岃繍琛屽唴瀛橀珮鏁堢増鏈�
python main_efficient.py --mode train --data_path "D:/tool/dataset/source_data/train_data" --max_samples 500000

# 3. 鐩戞帶鍐呭瓨浣跨敤
python monitor_memory.py

# 4. 閫愭�ュ�炲姞鏁版嵁閲�
python main_efficient.py --mode train --data_path "D:/tool/dataset/source_data/train_data" --max_samples 1000000
```

### 鑱斿悎璁�缁�

```bash
python main_efficient.py --mode train \
    --data_path "D:/tool/dataset/source_data/train_data" \
    --batch_size 64 \
    --epochs 20 \
    --max_samples 100000
```

### 鍗曠嫭璁�缁�

```bash
# 鍗曠嫭璁�缁冨�氱洰鏍囬�勬祴
python main_separate.py --mode predictor \
    --data_path "D:/tool/dataset/source_data/train_data" \
    --batch_size 64 \
    --epochs 50 \
    --output_dir ./output_predictor

# 鍗曠嫭璁�缁冪粍鍚堜紭鍖栨ā鍨�
python main_separate.py --mode portfolio \
    --data_path "D:/tool/dataset/source_data/train_data" \
    --predictor_model ./output/training/checkpoints/best_predictor_model.pth \
    --batch_size 64 \
    --epochs 100 \
    --output_dir ./output_portfolio

# 鍚屾椂璁�缁�2涓�妯″瀷
python main_separate.py --mode both \
    --data_path "D:/tool/dataset/source_data/train_data" \
    --batch_size 64 \
    --epochs 50 \
    --output_dir ./output_both
```

### 鎺ㄧ悊

```bash
# 鍩烘湰鎺ㄧ悊
python inference.py \
    --predictor_model ./output/training/checkpoints/best_predictor_model.pth \
    --portfolio_model ./output/training/checkpoints/final_portfolio_model.pth \
    --test_data ./test_stocks.csv

# 浣跨敤閰嶇疆鏂囦欢
python inference/predictor_inference.py \
    --model "./artifacts/checkpoints/best_predictor_model.pth" \
    --config "config.yaml" \
    --input "./data/test_data.csv" \
    --output "./output/predictions.json"

# 甯﹀洖娴嬬殑鎺ㄧ悊
python inference/predictor_inf.py \
    --model "./artifacts/checkpoints/best_predictor_model.pth" \
    --config "config.yaml" \
    --data_dir "D:/tool/dataset/source_data/inference_data/" \
    --output "./output/2025_backtest" \
    --batch_size 128 \
    --device cuda \
    --scalers ./artifacts/checkpoints/predictor_scalers.pkl \
    --run_backtest \
    --weights ./artifacts/checkpoints/best_adaptive_weights.pkl
```

### 澶氱洰鏍囬�勬祴妯″瀷鍥炴祴

#### 绀轰緥1锛氫娇鐢ㄩ粯璁ゅ弬鏁拌繘琛�2025骞村洖娴�

```bash
python inference/predictor_inference.py \
    --model "./artifacts/checkpoints/best_predictor_model.pth" \
    --config "config.yaml" \
    --data_dir "D:/tool/dataset/source_data/inference_data/" \
    --output "./output/2025_backtest" \
    --batch_size 128 \
    --device cuda \
    --scalers ./artifacts/checkpoints/predictor_scalers.pkl \
    --run_backtest
```

#### 绀轰緥2锛氭寚瀹氬洖娴嬫棩鏈熻寖鍥村拰鍙傛暟

```bash
python inference/predictor_inference.py \
    --model "./artifacts/checkpoints/best_predictor_model.pth" \
    --config "config.yaml" \
    --data_dir "./data" \
    --output_dir "./output/2025_backtest_q1" \
    --start_date "2025-01-01" \
    --end_date "2025-03-31" \
    --top_n 5 \
    --threshold 0.6 \
    --initial_capital 500000
```

#### 绀轰緥3锛氫娇鐢ㄤ笉鍚岀殑淇″彿绛栫暐

```bash
python inference/predictor_inference.py \
    --model "./artifacts/checkpoints/best_predictor_model.pth" \
    --config "config.yaml" \
    --data_dir "./data" \
    --output_dir "./output/2025_intraday" \
    --signal_strategy "intraday" \
    --top_n 15 \
    --threshold 0.7
```

#### 绀轰緥4锛氭寚瀹氭爣鍑嗗寲鍣ㄥ拰琛屼笟鏄犲皠璺�寰�

```bash
python inference/predictor_inference.py \
    --model "./artifacts/checkpoints/best_predictor_model.pth" \
    --config "config.yaml" \
    --data_dir "./data" \
    --output_dir "./output/2025_backtest_full" \
    --scaler_path "./artifacts/checkpoints/feature_scalers.pkl" \
    --sector_map_path "./artifacts/checkpoints/sector_to_idx.pkl"
```

#### 绀轰緥5锛氫娇鐢–PU杩涜�屾帹鐞嗭紙濡傛灉娌℃湁GPU锛�

```bash
python inference/predictor_inference.py \
    --model "./artifacts/checkpoints/best_predictor_model.pth" \
    --config "config.yaml" \
    --data_dir "./data" \
    --output_dir "./output/2025_backtest" \
    --device "cpu"
```

---

## 鏁版嵁棰勫�勭悊

### 璁�缁冮泦 JSONL 杞�浜岃繘鍒舵枃浠�

```bash
python data/preprocess_to_binary.py \
    --data_dir D:\tool\dataset\source_data\train_data \
    --output_dir D:\tool\dataset\source_data\train_data_binary_cache \
    --config config.yaml \
    --drop_shared_features
```

### 鎺ㄧ悊鏁版嵁闆� JSONL 杞�浜岃繘鍒舵枃浠�

```bash
python data/preprocess_infer_to_binary.py \
    --infer_jsonl D:/tool/dataset/feature_data/train_targets_20260324.jsonl \
    --seq_len 20 \
    --history_jsonl_dir D:/tool/dataset/feature_data/ \
    --meta_file D:/tool/dataset/source_data/train_data_binary_cache/meta.pkl \
    --output_dir D:/tool/dataset/source_data/infer_data_binary_cache
```

### 浠庝簩杩涘埗鏂囦欢璁�缁�

```powershell
Start-Process -FilePath "D:\tool\pyclient\python396\python.exe" `
    -ArgumentList "main_separate.py --mode predictor --data_path D:/tool/dataset/source_data/train_data_binary_cache --batch_size 5120 --epochs 10 --output_dir ./output_predictor --config config.yaml" `
    -WorkingDirectory "D:\tool\pycharm_workspace\Hephaestus-Forge\" `
    -WindowStyle Hidden `
    -RedirectStandardOutput "train.log" `
    -RedirectStandardError "train.err"
```

### 浠庝簩杩涘埗鏂囦欢鎺ㄧ悊

```bash
python inference/infer_from_binary.py \
    --model_path D:/tool/pycharm_workspace/Hephaestus-Forge/checkpoints/best_predictor_model.pth \
    --meta_file D:/tool/dataset/source_data/train_data_binary_cache/meta.pkl \
    --data_dir D:/tool/dataset/source_data/infer_data_binary_cache \
    --config config.yaml \
    --output_dir D:/tool/pycharm_workspace/Hephaestus-Forge/inference_results \
    --batch_size 128
```

---

## Windows 杩涚▼绠＄悊

### 鏌ヨ�㈣繘绋�

```powershell
# 鍒楀嚭鎵�鏈� Python 杩涚▼
Get-Process python* | Format-List *

# 鏌ョ湅鎸囧畾杩涚▼鐨勫懡浠よ��
Get-CimInstance Win32_Process -Filter "ProcessId = 67512" | 
    Format-List Name, ProcessId, CommandLine
```

### 缁堟�㈣繘绋�

```powershell
# 鍩烘湰鐢ㄦ硶锛堝彂閫佺粓姝�淇″彿锛屽厑璁歌繘绋嬫竻鐞嗭級
Stop-Process -Id 41860

# 濡傛灉杩涚▼鏃犲搷搴旓紝寮哄埗缁堟��锛堢珛鍗崇粨鏉燂級
Stop-Process -Id 67512 -Force
```

### 鍚庡彴鍚�鍔ㄨ��缁冩祦绋�

```powershell
Start-Process -FilePath "D:\tool\pyclient\python396\python.exe" `
    -ArgumentList "main_separate.py --mode predictor --data_path D:/tool/dataset/source_data/train_data --batch_size 64 --epochs 20 --output_dir ./output_predictor --config config.yaml" `
    -WorkingDirectory "D:\tool\pycharm_workspace\Hephaestus-Forge\" `
    -WindowStyle Hidden `
    -RedirectStandardOutput "train.log" `
    -RedirectStandardError "train.err"
```

---

## 閰嶇疆鏂囦欢

涓婚厤缃�鏂囦欢锛歚config.yaml`

妯″瀷閰嶇疆锛�
- `recall/top10_exploration/config.py`锛堝弻濉旀ā鍨嬮厤缃�锛�
- `conf/config.ini`锛堥�氱敤閰嶇疆锛�

---

## 璁稿彲璇�

鏈�椤圭洰閬靛惊 MIT 璁稿彲璇併��
