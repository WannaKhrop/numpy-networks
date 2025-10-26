from Network.Network import Network

class Discriminator(Network):
    
    def __init__(self, layers, final_activation='linear', loss=None):
        super().__init__(layers, final_activation, loss)
        
    def clip(self, low, high):
        
        for layer in self.layers:
            layer.clip(low, high)
            
    def describe(self):
        
        print('Discriminator Network:')
        super().describe()