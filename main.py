import pygame
import pandas as pd
import numpy as np
from model import forward_prop


def main():
    data = np.load("weights.npz")

    w1 = data['w1']; b1 = data['b1'];w2 = data['w2']; b2 = data['b2'];w3 = data['w3']; b3 = data['b3']

    pygame.init()
    screen = pygame.display.set_mode((280, 280))
    screen.fill((0, 0, 0))
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    running = False
                if event.key == pygame.K_c:
                    screen.fill((0, 0, 0))
                if event.key == pygame.K_RETURN:
                    recognize(screen, w1, b1, w2, b2, w3, b3)
        if pygame.mouse.get_pressed()[0]:
            pos = pygame.mouse.get_pos()
            pygame.draw.circle(screen, (255, 255, 255), pos, 15)
        pygame.display.flip()
                    
    pygame.display.set_caption("Draw a digit (Press 'ENTER' to recognize, Press 'c' to clear, 'q' to quit)")

def recognize(screen, w1, b1, w2, b2, w3, b3):
    screenshot = pygame.surfarray.array3d(screen)

    data = screenshot[:,:,0]
    data = data.T

    data = np.reshape(data, (28, 10, 28, 10)).mean(axis=(1,3))
    data = data/255
    data = np.reshape(data, (-1, 1))

    z1, a1, z2, a2, z3, a3 = forward_prop(w1, b1, w2, b2, w3, b3, data)
    prediction = np.argmax(a3, 0)
    
    print("Prediction: " + str(prediction[0]))

if __name__ == "__main__":
    main()