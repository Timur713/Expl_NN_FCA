"""Create and execute the single presentation notebook from the saved run."""
import os
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

md=nbf.v4.new_markdown_cell
code=nbf.v4.new_code_cell


def main():
    cells=[
      md("""# Концептуальные представления MLP на AwA2

**Вопрос.** Какие решения сети переживают переход к двум бинарным контекстам и насколько устойчивы полученные понятия?

Notebook работает из корня репозитория и по умолчанию использует сохранённый запуск. Поставьте `REBUILD=True` для полного повторения на CPU. Протокол closed-set, все 50 классов. Атрибуты относятся к классам и не являются входами MLP. [ТЗ](https://github.com/MariiaZueva/Expl_NN_FCA) · [AwA2](https://cvml.ista.ac.at/AwA2/) · [Статья](https://arxiv.org/abs/2209.13517)"""),
      code("""from pathlib import Path
import json, os, sys, subprocess
import numpy as np
import pandas as pd
from IPython.display import display, Image
from src.symbolic import literals, scale, fidelity, labels
from src.fca import extent
from src.artifacts import unpack
O = Path("build")
read = lambda name: json.loads((O/name).read_text())
csv = lambda name: pd.read_csv(O/name)
img = lambda name: display(Image(filename=str(O/"figures"/(name+".png")), width=900))
REBUILD = False
if REBUILD:
    for name in ("download", "train", "evaluate", "local", "rules_extra", "figures"):
        subprocess.run([sys.executable, "-m", "src."+name], check=True)
else:
    unpack()

d = np.load(O/"splits.npz")
tr, va, te = [d[k] for k in ("train", "val", "test")]
print(read("data_audit.json"))"""),
      md("""## 1. EDA и контроль утечки

Удаляем *до разбиения* все строки из групп с одинаковым вектором и конфликтом классов. Дубли при согласии метки были бы сведены к одной строке. Это проверка точного совпадения эмбеддингов, не поиск перцептивных дублей. Публикация AwA2 рекомендует class-disjoint split для zero-shot, но здесь по ТЗ все классы присутствуют в train/val/test. Замороженный эмбеддер ResNet101 предобучен на ILSVRC, где классы частично совпадают с AwA2.

В train оцениваем mean/std, веса MLP, пороги, суррогаты, O-понятия и логические правила. В validation выбираем эпоху и схему. Test не участвует в подборе."""),
      code("""counts = pd.DataFrame({k:np.bincount(d["y"][d[k]], minlength=50) for k in ("train","val","test")}, index=d["classes"])
assert (counts > 0).all().all()
assert len(np.unique(np.r_[tr, va, te, d["excluded"]])) == len(d["y"])
display(counts.agg(["sum","min","median","max"]))
display(counts.sort_values("train",ascending=False).head())
img("class_distribution")"""),
      md("""## 2. Чёрный ящик и числовые O / W

MLP: 2048 → 128 ReLU → 16 ReLU/SiLU/Tanh → 50. Три seed, AdamW, early stopping по validation cross-entropy. Accuracy проверяет ground truth. Fidelity — позже — проверяет согласие с чёрным ящиком. O — реакции нейронов на изображения. W — выходные веса этих нейронов по классам."""),
      code("""train = pd.DataFrame(read("training.json")).drop(columns="history")
display(train.round(4))
act, seed = "tanh", 17
v = np.load(O/"models"/f"{act}_{seed}_views.npz")
o,w,b,y = [v[k] for k in ("O","W","bias","pred")]
# einsum avoids spurious Accelerate floating-point status warnings on some macOS wheels.
assert np.array_equal((np.einsum("ij,kj->ik",o[te],w)+b).argmax(1),y[te])
print("O train:", o[tr].shape, "W:", w.shape, "bias:", b.shape)
display(pd.DataFrame(w[:5],index=d["classes"][:5],columns=labels()[:16]).round(2))"""),
      md("""## 3. Бинаризация, baseline и Contrast-MI

Литерал nⱼ означает строгое превышение порога, !nⱼ означает ≤ порога. Сравниваем ноль, скалярные среднее и медиану, поколоночные медианы. Contrast-MI максимизирует MI между битом O и решением MLP на train при равных весах классов, а веса W центрирует по классам. Две абляции сравнивают вклад половин. O-суррогаты не читают W, W-1NN использует непосредственно оба контекста. При равном расстоянии выбирается первая строка."""),
      code("""choice = read("choices.json")
method = choice[act][str(seed)]["winner"]
threshold = read("thresholds.json")[f"{act}_{seed}"][method]
ob,wb = scale(o,threshold["O"]), scale(w,threshold["W"])
OD,WD = literals(ob), literals(wb)
sv = np.load(O/"models"/f"{act}_{seed}_symbolic.npz")
assert np.array_equal(OD,sv["O_D"]) and np.array_equal(WD,sv["W_D"])
print("Метод:",method, "O_D train:",OD[tr].shape, "W_D:",WD.shape)
display(pd.DataFrame(threshold,index=labels()[:16]).T.round(3))
ts = csv("threshold_survey.csv").query("split == 'test'")
display(ts.groupby(["activation","scaling"])[["unique_fraction","distinct_fraction","positive_O","positive_W"]].mean().round(3))
img("threshold_fidelity")"""),
      code("""cols = ["micro","macro"]
display(ts.groupby(["activation","scaling","surrogate"])[cols].mean().unstack().round(3))
display(csv("paired_delta.csv").query("seed == 17 and surrogate == 'symbolic_1nn'").round(4))"""),
      md("""**Интерпретация.** W разделяет все 50 классов при всех порогах, но это не гарантирует высокой fidelity при сопоставлении O с W. При нуле ReLU и Swish в значительной мере кодируют разрежённость, а Tanh хорошо разделяет решения по знаку. Contrast-MI улучшает ноль для ReLU и Swish, но не побеждает лучший стандартный 1-NN на validation. Для сравнения с весовым baseline и абляциями используйте таблицу выше."""),
      md("""## 4. FCA: фрагменты, компактность, pure / α-weak

Caspailleur даёт операторы Галоа. Close-by-One перечисляет все замкнутые интенты при min support O 3,5% и W 10%. Затем длина ≤6 и top 20. Ранжирование O по WRAcc, W по поддержке. Узлы диаграмм включают общий верхний элемент для ориентации. Вес ребра — отношение размеров экстентов. Пунктир означает покрытие только в изображённом фрагменте.

Pure: train purity = 1. α-weak: train purity ≥0,80. Class label для понятия — доминирующий на train класс по мнению MLP. Проверка чистоты и покрытия O идёт на test."""),
      code("""fc = csv("fca_metrics.csv")
pick = fc[fc.apply(lambda r: r["scaling"] == choice[r["activation"]]["17"]["winner"],axis=1)]
display(pick[["activation","kind","mode","frequent_concepts","bounded_concepts","eval_n","eval_coverage","eval_mean_purity","eval_mean_intent"]].round(4))
img("lattice_tanh_O_main")
img("lattice_tanh_W_zoom")
concept = read("tanh_O_main.json")["selected"][0]
mask = extent(OD[tr],[labels().index(m) for m in concept["intent"]])
assert np.array_equal(tr[mask], concept["extent_ids"])
print("Пример A:",len(tr[mask]),"изображений; B:",concept["intent"])
print("Несколько объектов:",d["files"][tr[mask][:4]])"""),
      md("""## 5. Импликации и фоновые атрибуты

Proper premise означает, что заключение истинно на экстенте предпосылки, но не следует из меньшей предпосылки. При длине ≤3 и min support 8% коротких правил O нет. Длинные правила ищем отдельно по частым полным кодам, точность на train не считается подтверждением на test. В W есть короткие правила и отдельная проверка на 10 удержанных классовых строках.

Фоновый контекст C — классы × 85 бинарных свойств. В обоих направлениях BeamSearch с WRAcc ищет связи W и C, а не связь атрибутов с разметкой изображений. Разбиение 40/10 по строкам классов для проверки ассоциаций, это не zero-shot обучение."""),
      code("""print("C:",d["class_attributes"].shape)
for a in ("relu","swish","tanh"):
    rr = read(f"{a}_rules_supplement.json")
    print(a, "O длинных:",len(rr["O_long"]),
          "W коротких:",len(read(f"{a}_W_main.json")["implications"]),
          "W классовая проверка:",len(rr["W_class_holdout"]))
display(pd.DataFrame(rr["O_long"][:3]).round(3))
sem=read("relu_semantics.json")
sel=pd.DataFrame(sem["rules"]).groupby("direction",sort=False).head(2)
display(sel[["direction","premise","conclusion","support_discovery","confidence_discovery","n_holdout","confidence_holdout"]].round(3))"""),
      md("""## 6. Трассировка двух решений

Для предсказанного класса показываем 5 нейронов с максимальным |w|. A — все train-объекты с выбранным литералом O, B — его замыкание. Вес **не** является вероятностью. В соседнем столбце эмпирическая доля предсказаний класса внутри A. Вклад в маржу учитывает разность весов между победителем и ближайшим конкурентом. Входные координаты эмбеддинга не имеют человеческих названий. Три крупнейших вклада в предактивацию найдено точным разложением по координатам при фиксированных ReLU-воротах первого слоя."""),
      code("""trace=read("object_traces.json")
for q in trace["cases"]:
    print(q["file"],q["true"],"→",q["pred"],"против",q["runner_up"])
    print("Маржа:",q["logit"]-q["runner_up_logit"],"= сумма вкладов + Δbias")
    np.testing.assert_allclose(sum(q["all_margin_contributions"])+q["margin_bias"],
                               q["logit"]-q["runner_up_logit"],atol=2e-5)
    tab=pd.DataFrame(q["neurons"])
    display(tab[["O_closed_intent","O_extent_n","P_teacher_class_given_concept","W_literal","weight",
                 "hidden","contribution","margin_contribution","O_extent_examples"]].round(3))
    print("Классовые свойства справочно:",", ".join(q["semantic_tags"][:10]))"""),
      md("""Для касатки n07 помогает победить dolphin, а n11 при положительном вкладе в её логит немного снижает маржу относительно dolphin. Для горбатого кита крупный вес n12 даёт небольшой отрицательный вклад из-за слабой активации, а n06 поддерживает победу над blue whale. Это проверяемая численная трассировка, а не утверждение о свойствах, визуально найденных в фото."""),
      md("""## 7. Сравнения и устойчивость

Четыре стандартных глобальных суррогата на вещественном O и два ближайших класса на вещественном W. Для локального эталона и глобальных моделей сравниваем предсказания на одинаковых масках. Локальный Ridge подгоняется отдельно для каждого якоря. Эту искусственную окрестность нельзя смешивать с обычной test-выборкой.

Устойчивость оценивается тремя независимыми способами. Training — заменяем seed и сопоставляем нейроны на train по корреляции. Threshold — сдвигаем пороги на ±0,05/0,10 SD. Bootstrap — заново строим фрагмент на ресэмпле train O. Jaccard считается по точному совпадению интентов."""),
      code("""display(csv("surrogates.csv").pivot(index="surrogate",columns="activation",values="micro").round(4))
loc=csv("local_comparison.csv")
display(loc.groupby(["activation","met"])[["kernel_weighted_agreement","anchor_agreement"]].mean().round(3))
st=csv("stability.csv")
display(st.groupby(["axis","activation"])[["intent_j_O","intent_j_W","teacher_agreement","delta_symbolic_1nn_micro"]].mean().round(4))
img("stability")"""),
      md("""## Вывод

Символическая пара даёт проверяемое частичное объяснение. Для Tanh fidelity обычно высока, но идентичность top-20 интентов не переносится при переобучении. Pure и α-weak показывают компромисс между чистотой и покрытием. Атрибуты и длинные импликации полезны как описательные гипотезы в пределах измеренной поддержки, а не как универсальные правила. См. [PDF-отчёт](output/pdf/report.pdf) и [презентацию](output/pdf/slides_academic_en.pdf).""")
    ]
    n=nbf.v4.new_notebook(cells=cells,metadata={"kernelspec":{
        "display_name":"Python 3", "language":"python", "name":"python3"}})
    os.environ.setdefault("JUPYTER_CONFIG_DIR",str(Path(".jupyter").resolve()))
    NotebookClient(n,timeout=240,kernel_name="python3",
                   resources={"metadata":{"path":str(Path.cwd())}}).execute()
    nbf.write(n,"AwA2_FCA.ipynb")


if __name__=="__main__":
    main()
