import torch
import torch.nn as nn
import math


class CrossAttention(nn.Module):
    # h_hexagons -> las h de los hexagonos
    # queries -> queries que se van a lanzar para el attention
    # dim -> dimension de los datos despues re deducirse
    def __init__(self, h_hexagons, queries, dim = 64):
        super(CrossAttention, self).__init__()
        self.dim = dim
        self.k = nn.Linear(dim,dim) # Keys del attention
        self.v = nn.Linear(dim,dim) # Values del attention
        self.q = nn.Linear(dim,dim)
        self.h_hexagons = h_hexagons

    def forward(self, h_hexagonos, query):
        key = self.k(h_hexagonos) # key de cada hexagono - palabra (1571,64)
        value = self.v(h_hexagonos) # value de cada hexagono - palabra (1571,64)
        query  = self.q(query) # query de entrada (N,64)

        # Aplicamos cada uno de las queries (jugadas legales) contra cada uno de los hexagonos
        # obteniendo un forma 1571 x N queries, donde el contenido es el score
        # Query = 0 Hexagono =  0 score(0,0)= s1
        # Query = 0 Hexagono =  0 score(0,1)= s2
        # Query = 0 Hexagono =  0 score(0,2)= s3 ...
        score = torch.matmul(query, key.transpose(0, 1))/ math.sqrt(self.dim) # calculem el score

        # Ahora aplicamos softmax para que cada query reparta su atención (sumando 1 - 100%)
        # dando más peso a los hexágonos con el score más relevante
        attention = torch.softmax(score, dim=1)

        # Por cada softmax de cada hexagono [montaña, tropas, suministros, moral] lo suma
        # ejemplo con 2 queries x 3 hexagonos
        # Query 0 [0.7,0.2,0.1]
        # ValueH0 = [10, 2, 0, 8]
        # ValueH1 = [ 0, 8, 4, 6]
        # ValueH2 = [ 0, 4, 10, 2]
        # Contexto 0 =[0.7*10+0.2*0+0.1= 7, 0.7*2+0.2*8+0.1*4=3.4, 0.7*0+0.2*4+0.1*10=1.8, 0.7*8+0.2*6+0.1*2=7]
        context = torch.matmul(attention, value) # contexto es (N, 64) cada query tiene el contexto de cada hexagono

        return context


