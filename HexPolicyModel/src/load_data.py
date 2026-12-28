from json_reader_war_game import JsonReaderWarGame

def loadData(archivo):
    jsonReader = JsonReaderWarGame()
    return jsonReader.load(archivo)
