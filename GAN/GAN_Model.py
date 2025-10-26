import numpy as np
import json

from Network.Network import Network
from GAN.Generator import Generator
from GAN.Discriminator import Discriminator

from matplotlib import pyplot as plt

class GAN_Model:
    
    def __init__(self, generator, discriminator):
        
        # define generator and discriminator
        self.generator = generator
        self.discriminator = discriminator
        
    def describe(self):
        
        # describe generator and discriminator
        self.generator.describe()
        print('\n|||||||||||||||||||||||||||||||||||||||||||||\n')
        self.discriminator.describe()
        
    def discriminator_step(self, X_data, indexes, lr):
        ## prepare samples
        size = len(indexes)
        
        samples = self.generate_samples(size)
        x = np.vstack([X_data[indexes], samples])
        y = np.hstack([np.ones((1, size)), np.zeros((1, size))]) 
        
        # learn discriminator
        dscr_loss = self.discriminator.run_learning(x=x, y=y, lr=lr)
        
        return dscr_loss / size
    
    def generator_step(self, batch_size, lr):
        # prepare samples
        x = self.generate_samples(batch_size)
        y = np.ones((1, batch_size))
        
        # get_predicts of discriminator
        dscr_predict = self.discriminator.predict(x, batch_size=batch_size).T
        
        # calculate loss
        loss = self.discriminator.finalizer.calculate_loss(dscr_predict, y)
        
        # get initial sensetivities. Use finalizer of discriminator because finalizer of discriminator works 
        sensitivity = self.discriminator.finalizer.grad(dscr_predict, y)
        # backpropagation over discriminator (lr = 0.0 to save weights)
        sensitivity = self.discriminator.b_propagate(sensitivity, lr=0.0)
        
        # run backpropagation and update parameters
        self.generator.b_propagate(sensitivity, lr)
        
        return loss / batch_size
        
    
    def fit(self, X_data, batch_size=100, lr_gen=0.001, lr_dscr=0.001, n_epochs=50):
        
        self.loss_generator = []
        self.loss_discriminator = []
        
        for epoch in range(n_epochs):

            counter = 0
            start_time = time.time()
            
            print('Epoch #{}:'.format(epoch + 1), end=' ')
            for i in range(X_data.shape[0] // batch_size + (X_data.shape[0] % batch_size > 0)):
                
                # fit discriminator
                idx_from = i * batch_size
                idx_to = min(X_data.shape[0], (i + 1) * batch_size)
                indexes = range(idx_from, idx_to)
                
                dscr_loss = self.discriminator_step(X_data, indexes, lr_dscr)
                self.loss_discriminator.append(dscr_loss)
                
                # fit generator 
                gen_loss = self.generator_step(batch_size, lr_gen)
                self.loss_generator.append(gen_loss)
                
                if i * batch_size > (X_data.shape[0] / 5) * counter:
                    print('{}%'.format(round(100 * counter / 5)), end=' ')
                    counter += 1
                    
            print('100%')
            print('Time = {} sec'.format(round(time.time() - start_time, 2)))
            self.check_images()
            self.report()
                
    def stochastic_fit(self, X_data, batch_size=100, lr_gen=0.001, lr_dscr=0.001, n_rounds=10, n_critic=5):
        
        counter = 0
        start_time = time.time()
        
        self.loss_generator = []
        self.loss_discriminator = []
        
        for i in range(n_rounds):
            
            print('Round # {} / {}'.format(i, n_rounds))
            
            # fit descriminator
            for _ in range(n_critic):
                indexes = np.random.choice(np.arange(X_data.shape[0]), size=batch_size, replace=False)

                dscr_loss = self.discriminator_step(X_data, indexes, lr_dscr)
                self.loss_discriminator.append(dscr_loss)
                
            # fit generator
            if True:
                gen_loss = self.generator_step(batch_size, lr_gen)
                self.loss_generator.append(gen_loss)
            
            if (i + 1) % 200 == 0:
                self.check_images()
            
        
        print('Time = {} sec'.format(round(time.time() - start_time, 2)))
        self.report()
            
    def generate_samples(self, n_samples):
        return self.generator.generate(n_samples)
            
    def check_images(self):
        
        images = self.generate_samples(16)
        N = int(np.sqrt(images.shape[1]))
        images = images.reshape(-1, N, N)

        fig, axes = plt.subplots(4, 4, figsize=(3, 3))
        for i, ax in enumerate(axes.flat):
            ax.imshow(images[i], cmap='gray')
            ax.axis('off')
        plt.show()
        
    def report(self):
        
        plt.figure(figsize=(3, 2))
        plt.plot(self.loss_generator, color='r', label='Generator')
        plt.plot(self.loss_discriminator, color='b', label='Discriminator')
        
        plt.ylabel('BCE Loss')
        plt.xlabel('Round')
        plt.legend()
        plt.show()
        
    def to_json(self):
        
        data = {}
        data['generator'] = self.generator.to_json()
        data['discriminator'] = self.discriminator.to_json()
        
        return data
    
    def write_to_file(self, file_name):
        
        data = self.to_json()
        
        with open(file_name, "w") as outfile:
            json.dump(data, outfile)
            
        print('GAN was saved in file {}'.format(file_name))
        
    @staticmethod
    def load_from_file(file_name):
        
        data = None
        # Opening JSON file
        with open(file_name, 'r') as openfile:
            data = json.load(openfile)
        
        # restore generator
        generator = data['generator']
        layers = [Network.restore(layer) for layer in generator['layers']]
        finalizer = generator['finalizer']
        
        generator = Generator(layers, finalizer['activation'], finalizer['loss'])
        
        # restore generator
        discriminator = data['discriminator']
        layers = [Network.restore(layer) for layer in discriminator['layers']]
        finalizer = discriminator['finalizer']
        
        discriminator = Discriminator(layers, finalizer['activation'], finalizer['loss'])
        
        print('Network is loaded')
        
        return GAN_Model(generator, discriminator)