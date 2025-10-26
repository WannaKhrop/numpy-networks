import numpy as np
from GAN.GAN_Model import GAN_Model

class WGAN(GAN_Model):
    
    def __init__(self, generator, discriminator, clip_abs=0.05):
        super().__init__(generator, discriminator)
        self.clip_abs = clip_abs 
    
    def discriminator_step(self, X_data, indexes, lr):
        
        size = len(indexes)
        
        ## prepare samples
        samples = self.generate_samples(size)
        x = np.vstack([X_data[indexes], samples])
        predict = self.discriminator.predict(x, batch_size=x.shape[0]).T.reshape(2, size)
        
        real_out, fake_out = np.split(predict, 2)        
        # calculate_loss
        loss = np.sum(real_out - fake_out)
        
        # learn discriminator
        grad = np.hstack([-1.0 * np.ones_like(real_out), np.ones_like(fake_out)])
        self.discriminator.b_propagate(sensitivity=grad, lr=lr)
        
        #clip discriminator 
        self.discriminator.clip(low=-self.clip_abs, high=self.clip_abs)
        
        return loss / size
    
    def generator_step(self, batch_size, lr):
        # prepare samples
        x = self.generate_samples(batch_size)
        
        # get_predicts of discriminator
        dscr_predict = self.discriminator.predict(x, batch_size=batch_size).T
        
        # calculate loss
        loss = np.sum(dscr_predict)
        
        # get initial sensetivities. Use finalizer of discriminator because finalizer of discriminator works 
        sensitivity = -1.0 * np.ones_like(dscr_predict)
        # backpropagation over discriminator (lr = 0.0 to save weights)
        sensitivity = self.discriminator.b_propagate(sensitivity, lr=0.0)
        
        # run backpropagation and update parameters
        self.generator.b_propagate(sensitivity, lr)
        
        return loss / batch_size