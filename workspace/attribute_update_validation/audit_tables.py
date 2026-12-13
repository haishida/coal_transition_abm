"""Inventory the v0.2 references and scan model source for bare method expressions."""
import ast

from run import BASE, FIX, ROOT, SOURCES, save, sha

references = [
    ("agents.py", "Human.cultivate", "149–163", "Noneで終了。Farmは所有設定と呼び出し。耕作可能なForestは型と所有を変え、メソッド参照のみ。"),
    ("agents.py", "Field.type", "570–576", "_typeだけ更新。土地型索引や属性更新を呼ばない。"),
    ("agents.py", "_neighbor_fields / neighbor_*", "45–75", "キャッシュ対象は位置・半径別のField集合。候補は毎回型と在庫で選別。"),
    ("model.py", "FossilModel.__init__", "75–108", "初期配置で転換。初期統計の後、更新Step 0でFieldを更新。"),
    ("model.py", "FossilModel.put_mine_with_agents", "155–180", "導入Step 30で強制Forestから転換。直後にField.step_01。"),
    ("model.py", "FossilModel.step", "202–229", "Field更新、全Human食料、全Human燃料、全Human出生、Field在庫と履歴、期末記録。"),
    ("agents.py", "Human.off_spring / set_target_cell / fight", "360–489", "型、適性、所有者、居住者エネルギーで候補選択と競争。後継が既存Farmを耕作すると属性更新。"),
    ("agents.py", "Field.update_attribute", "596–617", "Farm分岐の代入は潜在量・採取費・輸送費の3属性。"),
    ("agents.py", "Field.step_02 / grow", "625–642,755–756", "Farmの年間生産量をpotentialで計算。在庫はpotential_Foodで設定。"),
    ("agents.py", "Field.step_03", "654–728,758–764", "履歴、放棄、森林復帰、炭鉱周囲doll設定。転換後の3属性を参照しない。"),
    ("agents.py", "Field.step_00 / step_01", "730–753", "単価の基礎値を更新後、型に従って属性を再設定。"),
    ("model.py", "FossilModel.update_df / step", "182–229", "DataCollectorと標準DataFrameは土地型や年間食料生産量を記録しない。"),
    ("stats.py", "stat_coal_extraction_cost", "217–236", "採取費用はMineのみに集計。"),
]
save("code_reference_inventory.csv", [dict(file=file, function=fn, lines=lines, finding=finding)
                                      for file, fn, lines, finding in references])
dependencies = [
    ("potential", "grow", "634", 3, "出生による転換後に参照。年間食料生産量のみ。標準値1.0で一致。"),
    ("potential_Food", "grow", "635", 2, "期末食料在庫を直接設定。欠落による差なし。"),
    ("extraction_cost", "collect_eat_food", "171–185", 1, "Farm専用。全食料調達は出生以前。初期配置・炭鉱導入の転換後はField.step_01が先行。"),
    ("extraction_cost / transportation_cost", "fuel_production_plan", "313–353", 1, "通常の呼び出しはForest/Mineで選別済み。転換後は候補外。燃料フェーズも出生に先行。"),
    ("extraction_cost", "stat_coal_extraction_cost", "stats.py", 3, "期末に参照する採取費用はMineだけ。"),
    ("extraction_cost / transportation_cost", "set_target_cell / fight", "410–479", 4, "出生フェーズの土地競争では転換前単価を参照しない。"),
    ("transportation_cost", "update_transportation_cost", "730–739", 4, "有効値を読まず、木材・石炭の基礎単価だけを変更。"),
]
save("attribute_dependency_inventory.csv", [dict(attribute=value, function=fn, lines=lines,
                                                 category=kind, finding=note)
                                            for value, fn, lines, kind, note in dependencies])
versions = {
    "v0_3_food_initialization": "導入時食料初期化は直接Humanの食料初期値を設定。Field属性更新が食料フェーズに先行。",
    "v0_4_forest_regeneration": "再生率はForestの在庫経路に適用。Farm分岐の年間生産量と在庫の式は継承。",
    "v0_5_forest_convertibility": "耕作適性の設定が転換対象を変える。転換後の有効単価を適性判定に使わない。",
    "v0_5_coal_introduction": "coal_onlyは導入時の周辺Farm転換を省く。従来導入ではField更新が食料フェーズに先行。",
    "v0_5_fuel_preference": "選好・燃料配分規則は燃料フェーズに作用し、費用読取はForest/Mineの候補に限定。",
    "v0_6_feedback_ablation": "耕地上限は出生先選択とtype setterでFarm数を照合する。競争・出生への追加は観測。Farm在庫式と燃料候補選別を継承。",
}
rows = []
for version, mechanism in versions.items():
    path = ROOT / ("Coal_Transition_ABM_Revision_" + version) / "agents.py"
    data = path.read_bytes()
    lines = [i for i, line in enumerate(data.splitlines(), 1) if line.strip() == b"a.update_attribute"]
    rows.append(dict(version=version, file=str(path.relative_to(ROOT)), missing_call_lines=lines,
                     sha256=sha(data), mechanism=mechanism))
save("affected_model_versions.csv", rows)
bare = []
for directory in (BASE, FIX):
    modules = [ast.parse((directory / name).read_bytes()) for name in SOURCES]
    method_names = {item.name for module in modules for node in ast.walk(module)
                    if isinstance(node, ast.ClassDef) for item in node.body
                    if isinstance(item, ast.FunctionDef)}
    for name, module in zip(SOURCES, modules):
        for node in ast.walk(module):
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Attribute):
                bare.append(dict(model=directory.name, file=name, line=node.lineno,
                                 expression=ast.unparse(node.value),
                                 matches_local_method=node.value.attr in method_names))
save("bare_attribute_expressions.csv", bare)
