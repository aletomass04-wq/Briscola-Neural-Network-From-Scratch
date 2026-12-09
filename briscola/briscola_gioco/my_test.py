

def Test(punteggio_finale,mazzo_finale,mano_finale0,mano_finale1,briscola,turno,B):
    bol = B
    if bol == False:
         return bol
    if punteggio_finale != 120 and turno == True:
          bol = False
    if len(mazzo_finale) != 0 and turno == True:
        bol = False
    if (len(mano_finale0)!= 0 or len(mano_finale1) != 0) and turno == True:
        bol = False
    if turno == True and briscola not in mazzo_finale:
         bol = False


    return bol
