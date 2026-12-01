% A.Babaei
% Time 11:15 , Date 16/8/2024
clc; clear; close all;
%% Genetic_Algorithm
function [best_solution, best_fitness] = genetic_algorithm(fitness_function, n_genes, population_size, n_generations, crossover_prob, mutation_prob)

    % Initialization
    population = rand(population_size, n_genes);
    best_fitness = -inf;
    best_solution = [];

    % Main Loop
    for gen = 1:n_generations
        % Evaluation
        fitness = arrayfun(fitness_function, population);
        
        % Selection
        [~, sorted_idx] = sort(fitness, 'descend');
        population = population(sorted_idx, :);
        fitness = fitness(sorted_idx);
        
        % Store the best solution
        if fitness(1) > best_fitness
            best_fitness = fitness(1);
            best_solution = population(1, :);
        end
        
        % Create next generation
        next_population = population(1:2, :); % Elitism (keeping the best 2)
        
        while size(next_population, 1) < population_size
            % Selection
            parents = population(tournament_selection(fitness), :);
            
            % Crossover
            if rand < crossover_prob
                crossover_point = randi([1, n_genes-1]);
                child1 = [parents(1, 1:crossover_point), parents(2, crossover_point+1:end)];
                child2 = [parents(2, 1:crossover_point), parents(1, crossover_point+1:end)];
            else
                child1 = parents(1, :);
                child2 = parents(2, :);
            end
            
            % Mutation
            child1 = mutate(child1, mutation_prob);
            child2 = mutate(child2, mutation_prob);
            
            % Add to next population
            next_population = [next_population; child1; child2];
        end
        
        population = next_population(1:population_size, :);
    end
end

function idx = tournament_selection(fitness)
    tournament_size = 3;
    candidates = randi([1, length(fitness)], [1, tournament_size]);
    [~, best_candidate_idx] = max(fitness(candidates));
    idx = candidates(best_candidate_idx);
end

function mutated = mutate(chromosome, mutation_prob)
    mutated = chromosome;
    for i = 1:length(chromosome)
        if rand < mutation_prob
            mutated(i) = rand;
        end
    end
end
