from JsonReaderWarGame import JsonReaderWarGame

def loadData(archivo):
    jsonReader = JsonReaderWarGame()
    return jsonReader.load(archivo)
