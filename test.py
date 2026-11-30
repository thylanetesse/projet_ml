# library 
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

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

# question 1

colonnes_retard = pay_cols                                   # PAY_1 ... PAY_6 (statut de remboursement)
colonnes_factures = [f"BILL_AMT{i}" for i in range(1, 7)]    # montants des relevés
colonnes_paiements = [f"PAY_AMT{i}" for i in range(1, 7)]    # montants payés


# Ajt de variables de comportement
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

### à continuer 

SEUIL = 0.3  
res = X_test[["SEX", "EDUCATION", "MARRIAGE", "AGE"]].copy()
res["reel"] = y_test
res["pred"] = (proba_test >= SEUIL).astype(int)   # 1 = client refusé (prédit en défaut)
res["TRANCHE_AGE"] = pd.cut(res["AGE"], bins=[20, 30, 40, 50, 80], right=False)

def bilan(col):
    def calcul(g):
        defauts = g[g["reel"] == 1]
        bons = g[g["reel"] == 0]
        return pd.Series({
            "nb_clients": len(g),
            "defaut_reel": g["reel"].mean(),
            "defauts_non_detectes": (defauts["pred"] == 0).mean(),
            "bons_clients_refuses": (bons["pred"] == 1).mean(),
        })
    return res.groupby(col, observed=True).apply(calcul).round(3)

for col in ["SEX", "TRANCHE_AGE", "EDUCATION", "MARRIAGE"]:
    print(bilan(col), "\n")
