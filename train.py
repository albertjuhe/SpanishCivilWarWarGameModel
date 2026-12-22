from LoadData import loadData
from BuildTiradaTensor import buildTiradaTensor

def main():
    dataset = loadData()
    vector_paso = buildTiradaTensor(dataset)
    print("Paso completo:", vector_paso.shape)

if __name__ == "__main__":
    main()