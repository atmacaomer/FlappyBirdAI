import neat.config
import neat.population
import neat.statistics
import pygame
import random
import neat
import os


SCREEN_WIDTH = 800
SCREEN_HEIGHT = 800
BIRD_WIDTH = 100
BIRD_HEIGHT = 100
GROUND_HEIGHT = 100
PIPE_WIDTH = 80
PIPE_SPEED = 8
DOUBLE_PIPE_PROB = 1
PLAYABLE_FIELD = SCREEN_HEIGHT - GROUND_HEIGHT
UP = 5
DOWN = 0.5
MAX_VEL_D = 7
MAX_VEL_U = 8



class Score():
    def __init__(self):
        self.counter = 0


class Bird():

    def __init__(self , start_x , start_y):
        self.bird_img = pygame.image.load("images\\bird.png")
        self.image = pygame.transform.scale(self.bird_img , (BIRD_WIDTH , BIRD_HEIGHT))
        self.bird_mask = pygame.mask.from_surface(self.image)
        self.bird_rect = self.image.get_rect()
        self.bird_rect.x = start_x
        self.bird_rect.y = start_y
        self.velocity = 0

    def draw_bird(self,screen):
        screen.blit(self.image , (self.bird_rect.x , self.bird_rect.y))

    def go_up(self):
        self.velocity -= UP

    def move(self):
        self.velocity += DOWN          
        
        if self.velocity > MAX_VEL_D:
            self.velocity = MAX_VEL_D

        if self.velocity < -MAX_VEL_U:
            self.velocity = -MAX_VEL_U

        self.bird_rect.y += self.velocity
        
        if self.bird_rect.y < 0:
            self.bird_rect.y = 0
        if self.bird_rect.y > PLAYABLE_FIELD - BIRD_HEIGHT - 20:
            self.bird_rect.y = PLAYABLE_FIELD - BIRD_HEIGHT - 20 

    def detect_collision(self , other_mask , other_position_x , other_position_y):
        self.condition = False
        if self.bird_mask.overlap(other_mask , (other_position_x-self.bird_rect.x , other_position_y-self.bird_rect.y)):
            self.condition = True
        if self.bird_rect.y <= 0:
            self.condition = True
        return self.condition
    
    def detect_score(self , pipe,score):
        if self.bird_rect.x >=  pipe.pipe_rect.x + PIPE_WIDTH+20:
            score.counter += 1
            return True
        else:
            return False
                
class Pipe():
    def __init__(self , start_x):
        self.double = False
        self.width = PIPE_WIDTH
        self.height = random.randint(150,350)
        self.vel = -PIPE_SPEED
        pipe_img = pygame.image.load("images\\pipe.png")
        self.image = pygame.transform.scale(pipe_img , (self.width , self.height))
        if random.random() < DOUBLE_PIPE_PROB:
            self.up_pipe_img = pygame.image.load("images\\pipe.png")
            self.bird_pass = random.randint(150,300)
            self.up_height = PLAYABLE_FIELD - self.height - self.bird_pass
            self.up_pipe_img = pygame.transform.flip(self.up_pipe_img,False,True)
            self.up_pipe_img = pygame.transform.scale(self.up_pipe_img,(self.width,self.up_height))
            self.double = True
            self.surface = pygame.Surface((self.width , self.up_height+self.height+self.bird_pass) , pygame.SRCALPHA)
            self.surface.blit(self.up_pipe_img,(0,0))
            self.surface.blit(self.image,(0,self.up_height+self.bird_pass))
        if not self.double:
            self.pipe_mask = pygame.mask.from_surface(self.image)
            self.pipe_rect = self.image.get_rect()
            self.pipe_rect.x = start_x
            self.pipe_rect.y = PLAYABLE_FIELD - self.height
        if self.double:
            self.pipe_mask = pygame.mask.from_surface(self.surface)
            self.pipe_rect = self.surface.get_rect()
            self.pipe_rect.x = start_x
            self.pipe_rect.y = 0

    
    def draw_pipe(self,screen):
        if not self.double:
            screen.blit(self.image , (self.pipe_rect.x , self.pipe_rect.y))
        if self.double:
            screen.blit(self.surface , (self.pipe_rect.x,self.pipe_rect.y))


    def move(self):
        self.pipe_rect.x += self.vel



def reset_game(bird,pipes,score):
    bird.bird_rect.x = 20
    bird.bird_rect.y = SCREEN_HEIGHT / 2
    pipes.clear()
    pipe = Pipe(SCREEN_WIDTH/2+50)
    pipes.append(pipe)
    score.counter = 0


def show_game_over(screen,score):
    background_img = pygame.image.load("images\\background.png")
    background_img = pygame.transform.scale(background_img,(SCREEN_WIDTH,SCREEN_HEIGHT))
    screen.blit(background_img,(0,0))
    font = pygame.font.Font(None,60)
    game_over_text = font.render("Game is Over!",True,(255,255,255))
    score_text = font.render(f"Score:{score.counter}",True,(255,255,255))
    screen.blit(game_over_text,(SCREEN_WIDTH/2-game_over_text.get_width()/2,100))
    screen.blit(score_text,(SCREEN_WIDTH/2-score_text.get_width()/2,200))


def main(genomes,config):
    run = True
    game_over = False
    game_start = 0
    pygame.init()

    screen = pygame.display.set_mode((SCREEN_WIDTH , SCREEN_HEIGHT))
    background_img = pygame.image.load("images\\background.png")
    background_img = pygame.transform.scale(background_img , (SCREEN_WIDTH , SCREEN_HEIGHT))
    ground_img = pygame.image.load("images\\ground.png")
    ground_img = pygame.transform.scale(ground_img , (SCREEN_WIDTH , GROUND_HEIGHT))

    clock = pygame.time.Clock()

    score = Score()
    score_text = pygame.font.Font(None,74)
    score_text_surface = score_text.render(str(score.counter),True,(255,255,255))

    
    networks = []
    gens = []
    birds = []
    for _ , g in genomes:
        network = neat.nn.FeedForwardNetwork.create(g,config)
        networks.append(network)
        birds.append(Bird(20,SCREEN_HEIGHT/2))
        g.fitness = 0
        gens.append(g)
    
    pipes = [Pipe(SCREEN_WIDTH/2+50)]

    while run:

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                run = False
                pygame.quit()
                break
        pipe_idx = 0
        if len(birds) > 0:
            if len(pipes) > 1 and birds[0].bird_rect.x > pipes[0].pipe_rect.x + PIPE_WIDTH:
                pipe_idx += 1
        else:
            game_over = True


        for idx,bird in enumerate(birds):
            bird.move()
            gens[idx].fitness += 0.1
            output = networks[idx].activate((bird.bird_rect.y,
                                            bird.bird_rect.y-pipes[pipe_idx].up_height,
                                            bird.bird_rect.y-pipes[pipe_idx].height,
                                            pipes[pipe_idx].pipe_rect.x-bird.bird_rect.x))
            if output[0] > 0.5:
                bird.go_up()


        if game_over:
            if game_start == 0:
                game_start = pygame.time.get_ticks()
            show_game_over(screen,score)    
            if pygame.time.get_ticks() - game_start >= 2000:
                game_start = 0
                game_over = False
                run = False


        else:
            screen.blit(background_img , (0 , 0))
            screen.blit(ground_img , (0,PLAYABLE_FIELD))        
            for bird in birds:
                bird.draw_bird(screen)

            pipes_to_remove = []
            for pipe in pipes:
                pipe.draw_pipe(screen)
                pipe.move()
                for bird in birds:
                    if bird.detect_collision(pipe.pipe_mask,pipe.pipe_rect.x,pipe.pipe_rect.y)==True:
                        gens[birds.index(bird)].fitness -= 1
                        networks.pop(birds.index(bird))
                        gens.pop(birds.index(bird))
                        birds.pop(birds.index(bird))
                  
                    if bird.detect_score(pipe,score):
                        gens[birds.index(bird)].fitness += 5

                if pipe.pipe_rect.x < 400 and len(pipes) < 2:
                    new_pipe = Pipe(SCREEN_WIDTH)
                    pipes.append(new_pipe)
                if pipe.pipe_rect.x < -PIPE_WIDTH:
                    pipes_to_remove.append(pipes.index(pipe))
                    
            for index in pipes_to_remove:
                pipes.pop(index)
            
           
            score_text_surface = score_text.render(str(score.counter),True,(255,255,255))
            screen.blit(score_text_surface,(SCREEN_WIDTH/2,30))
            
        
        pygame.display.update()
        clock.tick(60)

    pygame.quit()


def run(config_path):
    config = neat.config.Config(neat.DefaultGenome,neat.DefaultReproduction,neat.DefaultSpeciesSet,
                                neat.DefaultStagnation,config_path)
    p = neat.Population(config)
    p.add_reporter(neat.StdOutReporter(True))
    stats = neat.StatisticsReporter()
    p.add_reporter(stats)
    winner = p.run(main,50)


if __name__ == "__main__":
    local_dir = os.path.dirname(__file__)
    config_path = os.path.join(local_dir,"config-feedforward.txt")
    run(config_path)


