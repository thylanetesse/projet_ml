# library 
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.inspection import permutation_importance

# import
#print(os.getcwd())
#print(os.listdir())

path = "default of credit card clients.xlsx"
df = pd.read_excel(path, skiprows=1)

# vérif
print(df.head(5))
print(df.shape) 

df.info()
print(df.isna().sum().sum()) # => pas de valeurs manquantes
print(df.duplicated().sum()) # => pas de doublons

df = df.drop(columns="ID") 
# => il faut l'enlever pour ne pas qu'elle soit prise en var explicative

# nettoyage et mise en forme
df = df.rename(columns={"PAY_0" : "PAY_1",
                        "default payment next month" : "DEFAULT"})

print("Taux de défault :", df["DEFAULT"].mean().round(3))

for col in ["EDUCATION", "MARRIAGE"]:
    print(df[col].value_counts().sort_index(), "\n")
# => recodage des variables non documentés en autre
df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})

# => recodage status de remb non docu
# justification de mon choix : on s'intéresse au defaut donc ce qui compte c'est le retard,
# les valeurs -2 et 0 ne correspondent pas à un retard donc on les recode en -1 (pas de retard)
pay_cols = [f"PAY_{i}" for i in range(1, 7)]
df[pay_cols] = df[pay_cols].replace({-2: -1, 0: -1})
print(pd.Series(df[pay_cols].values.ravel()).value_counts().sort_index())


# découpage train / test 
SEED = 42
X = df.drop(columns="DEFAULT")
y = df["DEFAULT"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
print("Taux de défaut train/test :", y_train.mean().round(3), y_test.mean().round(3))

print(X_train.shape, X_test.shape) # vérif taille
print(y_train.shape, y_test.shape)

print(y_train.value_counts(normalize=True).round(3)) # vérif stratif
print(y_test.value_counts(normalize=True).round(3))

print(set(X_train.index) & set(X_test.index)) # pas de client dans les 2

print("DEFAULT" in X_train.columns) 


# question 1 :

colonnes_retard = pay_cols                                   # PAY_1 ... PAY_6 (statut de remboursement)
colonnes_factures = [f"BILL_AMT{i}" for i in range(1, 7)]    # montants des relevés
colonnes_paiements = [f"PAY_AMT{i}" for i in range(1, 7)]    # montants payés

# ajt de variables de comportement
def ajouter_variables_comportement(base):
    base = base.copy()

    # fréquence : combien de mois en retard sur 6
    base["NB_MOIS_RETARD"] = (base[colonnes_retard] > 0).sum(axis=1)

    # gravité : plus long retard observé (-1 = pas de retard -> on ramène à 0)
    base["RETARD_MAX"] = base[colonnes_retard].clip(lower=0).max(axis=1)

    # part de la dette remboursée : total payé / total facturé (relevés positifs)
    total_facture = base[colonnes_factures].clip(lower=0).sum(axis=1)
    total_paye = base[colonnes_paiements].sum(axis=1)
    base["PART_REMBOURSEE"] = np.where(total_facture > 0, total_paye / total_facture, 1.0)
    base["PART_REMBOURSEE"] = base["PART_REMBOURSEE"].clip(upper=1.0)

    # utilisation du plafond de crédit sur le dernier relevé
    base["TAUX_UTILISATION"] = base["BILL_AMT1"].clip(lower=0) / base["LIMIT_BAL"]
    return base

X_train = ajouter_variables_comportement(X_train)
X_test = ajouter_variables_comportement(X_test)

base_exploration = X_train.copy()
base_exploration["DEFAULT"] = y_train

taux_defaut_global = y_train.mean()

# Taux de défaut selon le statut de remboursement du dernier mois
print(base_exploration.groupby("PAY_1")["DEFAULT"].agg(["mean", "count"]).round(3), "\n")
# donc un client à jour le mois dernier fait défaut dans 13,7% des cas, avec 1 mois de retard le client fait défaut dans 34,4% des cas
# à partir de 2mois de retard c'est 69,4% de chance que le client fasse défaut et 76,7% avec 3mois de retard
# ensuite les effectifs sont plus faible il est plus diffile de conclure
# => l'écart le plus grand est entre 1 et 2 mois de retard

# graphqiue retard
taux_par_mois = pd.DataFrame({
    mois: base_exploration.groupby(mois)["DEFAULT"].mean()
    for mois in colonnes_retard
})
taux_par_mois.plot(marker="o")
plt.xlabel("Statut de remboursement (-1 = pas de retard, n = n mois de retard)")
plt.ylabel("Taux de défaut")
plt.title("Taux de défaut selon le statut, pour chacun des 6 mois")
plt.axhline(taux_defaut_global, color="grey", linestyle="--")
plt.show()
# c'est le niveau de retard qui compte, et le dernier mois (PAY_1) est le plus discriminant

# graphique taux de retard
tableau_frequence = base_exploration.groupby("NB_MOIS_RETARD")["DEFAULT"].agg(["mean", "count"]).round(3)
print("Taux de défaut selon le nombre de mois en retard")
print(tableau_frequence, "\n")

tableau_frequence["mean"].plot(kind="bar")
plt.axhline(taux_defaut_global, color="red", linestyle="--", label="taux moyen")
plt.xlabel("Nombre de mois en retard (sur 6)")
plt.ylabel("Taux de défaut")
plt.legend()
plt.show()
# le taux de défaut augmente avec le nombre de mois en retard 
# de 11,5 % sans retard à 69,7 % avec un retard chaque mois
# un seul mois de retard suffit à dépasser le taux moyen (22 %), et le plus grand saut est entre 0 et 1 mois de retard.

# gravité du retard, taux de défaut selon le plus long retard
print(base_exploration.groupby("RETARD_MAX")["DEFAULT"].agg(["mean", "count"]).round(3), "\n")
# le taux de défaut augmente avec la gravité du retard
# 11,5% pour aucun retard, 25,1% pour 1 mois
# puis 44% pour 2mois ce représente le double du raux moyen

# part de remboursement
for variable in ["PART_REMBOURSEE", "TAUX_UTILISATION"]:
    tranches = pd.qcut(base_exploration[variable], q=5, duplicates="drop")
    print(f"Taux de défaut selon {variable}")
    print(base_exploration.groupby(tranches, observed=True)["DEFAULT"].agg(["mean", "count"]).round(3), "\n")

# les client qui rembourse peu font défault dans 28,8% des cas
# contre 14,9% des cas pour ceux qui rembourse entre 25 et 87% de leurs crédit
# => donc le lien est décroissant

# 15,2% de defaut pour un client utilise entre 1 et 13% du plafond
# contre 27% au dela de 52%
# plus un client utilise son plafond plus le risque de défaut augmente

total_facture = X_train[colonnes_factures].clip(lower=0).sum(axis=1)
print((total_facture == 0).sum()) 
# nombre de client sans dette et leur taux de défaut

# poids de chaque comportement
variables_q1 = ["PAY_1", "NB_MOIS_RETARD", "PART_REMBOURSEE", "TAUX_UTILISATION"]
modele_q1 = LogisticRegression(max_iter=1000).fit(X_train[variables_q1], y_train)

rapports_de_chances = pd.Series(np.exp(modele_q1.coef_[0]), index=variables_q1).round(2)
print("Odds ratios (> 1 : augmente le risque de défaut, < 1 : le diminue)")
print(rapports_de_chances)
# PAY_1 est très fortement lié au défaut


# question 3

# le modèle de base (régression logistique)
variables_base = colonnes_retard + ["LIMIT_BAL", "AGE"]
modele_base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

# probabilités "honnêtes" sur le train (validation croisée)
# chaque client est prédit par un modèle qui ne l'a jamais vu
plis = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
proba_train_cv = cross_val_predict(modele_base, X_train[variables_base], y_train,
                                   cv=plis, method="predict_proba")[:, 1]

# hypothèse de coûts (valeurs fictives)
COUT_BON_CLIENT_REFUSE = 1       # on perd la marge d'un bon client
COUT_DEFAUT_NON_DETECTE = 5      # on perd le crédit non remboursé

# coût total pour chaque seuil possible
def cout_total(y_reel, proba, seuil, cout_defaut=COUT_DEFAUT_NON_DETECTE,
               cout_refus=COUT_BON_CLIENT_REFUSE):
    refuse = proba >= seuil                       # prédit "à risque" -> refusé
    defauts_non_detectes = ((~refuse) & (y_reel == 1)).sum()
    bons_clients_refuses = (refuse & (y_reel == 0)).sum()
    return cout_defaut * defauts_non_detectes + cout_refus * bons_clients_refuses

seuils = np.arange(0.05, 0.81, 0.01)
couts = [cout_total(y_train, proba_train_cv, s) for s in seuils]

tableau_seuils = pd.DataFrame({"seuil": seuils.round(2), "cout_total": couts})
SEUIL = tableau_seuils.loc[tableau_seuils["cout_total"].idxmin(), "seuil"]
print("Seuil qui minimise le coût (hypothèse 5 pour 1) :", SEUIL)
# avec l'hypothese fictive la banque fois refuse un client s'il a plus de 16% de risque de defaut

# graphique du coût selon le seuil
plt.plot(seuils, couts)
plt.axvline(SEUIL, color="green", linestyle="--", label=f"seuil optimal ({SEUIL})")
plt.axvline(0.5, color="red", linestyle="--", label="seuil par défaut (0,5)")
plt.xlabel("Seuil de probabilité (au-dessus : client refusé)")
plt.ylabel("Coût total sur le train")
plt.legend()
plt.show()

# sensibilité au rapport de coûts
print("\nSeuil optimal selon le coût d'un défaut non détecté (bon client refusé = 1)")
for rapport in [2, 3, 5, 10]:
    couts_r = [cout_total(y_train, proba_train_cv, s, cout_defaut=rapport) for s in seuils]
    seuil_r = seuils[int(np.argmin(couts_r))]
    seuil_theorique = 1 / (1 + rapport)
    print(f"rapport {rapport:>2} pour 1 : seuil optimal = {seuil_r:.2f}  "
          f"(seuil théorique = {seuil_theorique:.2f})")
# plus le défaut coute cher par rapport au refus plus le seuil baisse

# bilan sur le test, avec le seuil choisi
modele_base.fit(X_train[variables_base], y_train)
proba_test = modele_base.predict_proba(X_test[variables_base])[:, 1]

def bilan_test(seuil):
    refuse = proba_test >= seuil
    n_defauts = (y_test == 1).sum()
    n_bons = (y_test == 0).sum()
    defauts_non_detectes = ((~refuse) & (y_test == 1)).sum()
    bons_refuses = (refuse & (y_test == 0)).sum()
    return {
        "seuil": seuil,
        "defauts_non_detectes (%)": round(100 * defauts_non_detectes / n_defauts, 1),
        "bons_clients_refuses (%)": round(100 * bons_refuses / n_bons, 1),
        "cout_moyen_par_client": round(cout_total(y_test.to_numpy(), proba_test, seuil) / len(y_test), 3),
    }

print("\nBilan sur le test")
print(pd.DataFrame([bilan_test(0.5), bilan_test(SEUIL)]).to_string(index=False))
# le seuil depend donc du cout relatif des differentes erreurs

# le biais des clients sans dette
total_facture = X_train[colonnes_factures].clip(lower=0).sum(axis=1)
sans_dette = total_facture == 0

print("Clients sans dette :", sans_dette.sum())
print("Taux de défaut sans dette :", y_train[sans_dette].mean().round(3))
print("Taux de défaut avec dette :", y_train[~sans_dette].mean().round(3))
# 771 clients n'ont aucune dette sur les 6 mois et ils font défaut dans 35,8% des cas
# contre 21,7% pour les autres
# => en leur donnant PART_REMBOURSEE = 1 on les mélangeait avec les clients qui ont tout remboursé
# c'est ce qui faisait remonter le taux de défaut de la dernière tranche

# part remboursée uniquement chez les clients qui ont une dette
avec_dette = X_train[~sans_dette].copy()
avec_dette["DEFAULT"] = y_train[~sans_dette]
tranches = pd.qcut(avec_dette["PART_REMBOURSEE"], q=5, duplicates="drop")
print(avec_dette.groupby(tranches, observed=True)["DEFAULT"].agg(["mean", "count"]).round(3))
# une fois le biais enlevé le lien est bien décroissant
# 28,9% de défaut pour ceux qui remboursent moins de 4% de leur dette contre 14,9% pour ceux qui remboursent plus de 79%

# correction des variables et ajout de l'utilisation moyenne du plafond
def ajouter_variables_v2(base):
    base = base.copy()

    # indicateur : le client n'a aucune dette sur les 6 mois
    total_facture = base[colonnes_factures].clip(lower=0).sum(axis=1)
    base["SANS_DETTE"] = (total_facture == 0).astype(int)

    # part remboursée à 0 pour ce groupe, l'indicateur porte l'information
    base["PART_REMBOURSEE"] = base["PART_REMBOURSEE"].where(base["SANS_DETTE"] == 0, 0.0)

    # part du plafond utilisée en moyenne sur les 6 mois
    utilisation_mensuelle = base[colonnes_factures].clip(lower=0).div(base["LIMIT_BAL"], axis=0)
    base["TAUX_UTILISATION_MOYEN"] = utilisation_mensuelle.mean(axis=1)
    return base

X_train2 = ajouter_variables_v2(X_train)
X_test2 = ajouter_variables_v2(X_test)
toutes_variables = list(X_train2.columns)

print(X_train2[["TAUX_UTILISATION", "TAUX_UTILISATION_MOYEN"]].corr().round(2))
# l'utilisation moyenne est très corrélée à l'utilisation du dernier mois (0,91)
# elle apporte donc peu d'information en plus


# question 2

# les modèles comparés
# log_base : ma régression logistique de départ (référence)
# log_enrichie : régression logistique avec toutes les variables
# foret : random forest avec toutes les variables
var_cat = ["SEX", "EDUCATION", "MARRIAGE"]
var_num = [c for c in toutes_variables if c not in var_cat]

# variables catégorielles en 0/1, et standardisation des variables numériques pour la logistique
prep_lineaire = make_column_transformer(
    (OneHotEncoder(drop="first", sparse_output=False), var_cat),
    (StandardScaler(), var_num))

# pour la forêt pas besoin de standardiser
prep_arbres = make_column_transformer(
    (OneHotEncoder(sparse_output=False), var_cat),
    remainder="passthrough")

modeles = {
    "log_base": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), variables_base),
    "log_enrichie": (make_pipeline(prep_lineaire, LogisticRegression(max_iter=2000)), toutes_variables),
    "foret": (make_pipeline(prep_arbres, RandomForestClassifier(
        n_estimators=300, min_samples_leaf=20, n_jobs=-1, random_state=SEED)), toutes_variables),
}


# comparaison des modèles : AUC en validation croisée sur le train puis sur le test
# métrique choisie : l'AUC car seulement 22% de défauts, l'accuracy serait trompeuse
# (78% en ne prédisant jamais de défaut) et l'AUC ne dépend pas du seuil
resultats = {}
for nom, (modele, variables) in modeles.items():
    scores_cv = cross_val_score(modele, X_train2[variables], y_train, cv=plis, scoring="roc_auc")
    modele.fit(X_train2[variables], y_train)
    proba = modele.predict_proba(X_test2[variables])[:, 1]
    resultats[nom] = {"proba_test": proba,
                      "auc_test": roc_auc_score(y_test, proba)}
    print(f"{nom:13s} AUC validation croisée {scores_cv.mean():.4f} (± {scores_cv.std():.4f})"
          f" | AUC test {resultats[nom]['auc_test']:.4f}"
          f" | AUC-PR test {average_precision_score(y_test, proba):.4f}")
# log_base : 0,756 en validation croisée et 0,732 sur le test
# log_enrichie : 0,768 et 0,752 => les nouvelles variables apportent environ +0,02
# foret : 0,786 et 0,776 => c'est le meilleur modèle
# la forêt est aussi meilleure sur l'AUC-PR (0,556 contre 0,510), plus adaptée quand les défauts sont rares


# le gain de la forêt est-il réel ? intervalle de confiance de l'écart d'AUC (bootstrap sur le test)
rng = np.random.default_rng(SEED)
y_test_np = y_test.to_numpy()
for reference in ["log_base", "log_enrichie"]:
    ecarts = []
    for _ in range(1000):
        idx = rng.integers(0, len(y_test_np), len(y_test_np))
        ecarts.append(roc_auc_score(y_test_np[idx], resultats["foret"]["proba_test"][idx])
                      - roc_auc_score(y_test_np[idx], resultats[reference]["proba_test"][idx]))
    print(f"foret - {reference} : {np.mean(ecarts):+.4f}  IC 95 % "
          f"[{np.percentile(ecarts, 2.5):+.4f} ; {np.percentile(ecarts, 97.5):+.4f}]")
# la forêt gagne +0,044 d'AUC sur ma régression de départ, intervalle [+0,033 ; +0,055]
# l'intervalle ne contient pas 0 donc le gain est réel
# face à la logistique avec les mêmes variables le gain est plus petit : +0,025 [+0,016 ; +0,033]
# => environ 0,02 vient des nouvelles variables et 0,025 du modèle lui même


# seuil et coût pour chaque modèle (seuil choisi sur le train, bilan sur le test)
for nom, (modele, variables) in modeles.items():
    proba_cv = cross_val_predict(modele, X_train2[variables], y_train, cv=plis,
                                 method="predict_proba")[:, 1]
    couts_modele = [cout_total(y_train, proba_cv, s) for s in seuils]
    seuil_modele = seuils[int(np.argmin(couts_modele))]
    resultats[nom]["seuil"] = seuil_modele

    refuse = resultats[nom]["proba_test"] >= seuil_modele
    defauts_non_detectes = ((~refuse) & (y_test_np == 1)).sum() / (y_test_np == 1).sum() * 100
    bons_refuses = (refuse & (y_test_np == 0)).sum() / (y_test_np == 0).sum() * 100
    cout_moyen = cout_total(y_test_np, resultats[nom]["proba_test"], seuil_modele) / len(y_test_np)
    print(f"{nom:13s} seuil {seuil_modele:.2f} | défauts non détectés {defauts_non_detectes:.1f} %"
          f" | bons clients refusés {bons_refuses:.1f} % | coût moyen par client {cout_moyen:.3f}")
# avec l'hypothèse 5 pour 1 le coût moyen par client baisse de 0,618 (log_base) à 0,572 (forêt) soit environ -7%
# la forêt manque moins de défauts (31,0% contre 34,6%) pour à peu près le même nombre de bons clients refusés (29,4% contre 30,2%)
# mais le modèle manque quand même presque 1 défaut sur 3


# quelles variables comptent pour la forêt ? importance par permutation sur le test
# on mélange une variable au hasard et on regarde de combien l'AUC baisse
modele_foret, variables_foret = modeles["foret"]
importance = permutation_importance(modele_foret, X_test2[variables_foret], y_test,
                                    scoring="roc_auc", n_repeats=5,
                                    random_state=SEED, n_jobs=-1)
importance_variables = pd.Series(importance.importances_mean,
                                 index=variables_foret).sort_values(ascending=False)
print(importance_variables.head(8).round(4))
# PAY_1 est de loin la variable la plus importante (baisse de 0,029 d'AUC quand on la mélange)
# suivie de RETARD_MAX et NB_MOIS_RETARD => on retrouve les résultats de la question 1
# les variables de montant (utilisation du plafond, relevé) comptent beaucoup moins


# pour la question 4 on réutilise la forêt et son seuil
proba_test = resultats["foret"]["proba_test"]
SEUIL = resultats["foret"]["seuil"]

# question 4 : le modèle se trompe-t-il autant pour tous les groupes de clients ?
# à coller à la fin de test.py, après suite_modeles.py (utilise proba_test et SEUIL de la forêt)

# tableau de résultats sur le test, avec des libellés lisibles
res = X_test2[["SEX", "EDUCATION", "MARRIAGE", "AGE"]].copy()
res["SEX"] = res["SEX"].map({1: "homme", 2: "femme"})
res["EDUCATION"] = res["EDUCATION"].map({1: "master_ou_plus", 2: "licence", 3: "lycee", 4: "autre"})
res["MARRIAGE"] = res["MARRIAGE"].map({1: "marie", 2: "celibataire", 3: "autre"})
res["reel"] = y_test
res["proba"] = proba_test
res["pred"] = (proba_test >= SEUIL).astype(int)      # 1 = client refusé (prédit en défaut)
res["TRANCHE_AGE"] = pd.cut(res["AGE"], bins=[20, 30, 40, 50, 80], right=False)

# pour chaque groupe : taille, taux de défaut réel, taux de refus, les deux types d'erreur et l'AUC
def bilan_groupes(col):
    lignes = {}
    for groupe, g in res.groupby(col, observed=True):
        defauts = g[g["reel"] == 1]
        bons = g[g["reel"] == 0]
        lignes[groupe] = {
            "nb_clients": len(g),
            "defaut_reel": g["reel"].mean(),
            "taux_refus": g["pred"].mean(),
            "defauts_non_detectes": (defauts["pred"] == 0).mean(),
            "bons_clients_refuses": (bons["pred"] == 1).mean(),
            "auc": roc_auc_score(g["reel"], g["proba"]),
        }
    return pd.DataFrame(lignes).T.round(3)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
for col in ["SEX", "TRANCHE_AGE", "EDUCATION", "MARRIAGE"]:
    print(bilan_groupes(col), "\n")

# sexe : les femmes ont un peu plus de défauts non détectés (32,2% contre 29,4%)
# et les hommes un peu plus de bons clients refusés (31,3% contre 28,1%)
# les hommes sont plus refusés (40,5% contre 36,5%) mais ils font aussi un peu plus défaut (23,4% contre 21,3%)
# => écarts d'environ 3 points seulement, l'AUC est presque la même (0,779 et 0,771)

# âge : les défauts non détectés vont de 28% à 33% et les bons clients refusés de 26% (30-39 ans) à 34,5% (50 ans et plus)
# les 50 ans et plus sont les plus refusés à tort mais ils ne sont que 549 clients (environ 135 défauts)
# donc l'écart est fragile
# l'AUC reste entre 0,765 et 0,783 : le modèle classe à peu près aussi bien tous les âges

# études : c'est le groupe où les écarts sont les plus nets
# lycée : 35,3% de bons clients refusés contre 23,4% pour master ou plus
# à l'inverse les master ou plus ont le plus de défauts non détectés (34,6% contre 29,0% pour licence)
# ces écarts viennent en partie des vrais taux de défaut différents (25,7% au lycée contre 19,0% en master)
# le groupe "autre" (82 clients) est trop petit pour conclure (AUC de 0,626 non fiable)

# situation familiale : écarts faibles entre mariés et célibataires (bons clients refusés 29,2% et 29,5%)
# le groupe "autre" (75 clients) est trop petit pour conclure

# conclusion : le modèle ne se trompe pas exactement autant pour tous les groupes
# mais les écarts sont modérés (3 à 10 points) et plusieurs reposent sur de petits effectifs
# je n'ai pas calculé d'intervalles de confiance par groupe
# attention : la forêt utilise SEX, AGE, EDUCATION et MARRIAGE comme variables
# une piste serait de les retirer et de voir si les écarts entre groupes diminuent










