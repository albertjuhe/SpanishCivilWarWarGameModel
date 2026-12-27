from LoadData import loadData
from pathlib import Path

def main():
    for ruta in Path("../data").iterdir():
        if ruta.is_file():
            with open(ruta, "r", encoding="utf-8") as archivo:
                dataset = loadData(archivo.name)

if __name__ == "__main__":
    main()