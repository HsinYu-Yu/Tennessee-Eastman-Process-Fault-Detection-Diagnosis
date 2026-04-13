import pyreadr
def rdata_to_csv(path): 
    result = pyreadr.read_r(path)
    for name, df in result.items():
        df.to_csv(f"{name}.csv", index=False)
        print(f"Saved: {name}.csv")

# 使用
rdata_to_csv(r"C:\Users\bsnl2\Desktop\TE_data\data\TEP_FaultFree_Testing.RData")
rdata_to_csv(r"C:\Users\bsnl2\Desktop\TE_data\data\TEP_FaultFree_Training.RData")
rdata_to_csv(r"C:\Users\bsnl2\Desktop\TE_data\data\TEP_Faulty_Testing.RData")
rdata_to_csv(r"C:\Users\bsnl2\Desktop\TE_data\data\TEP_Faulty_Training.RData")
