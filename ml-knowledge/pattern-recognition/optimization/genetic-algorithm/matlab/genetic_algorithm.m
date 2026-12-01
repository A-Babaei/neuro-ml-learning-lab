function [bestSolution,bestValue,history] = genetic_algorithm(objective,nGenes,populationSize,nGenerations,crossoverProb,mutationProb,bounds,tournamentSize,eliteCount,maximize)
%GENETIC_ALGORITHM Real-coded GA with tournament selection and random-reset mutation.
% objective: handle mapping a 1-by-D candidate to a finite scalar.
% bounds: 2-by-D matrix [lower; upper], default [0;1] for every gene.
% maximize: true (default) maximizes; false minimizes.
if nargin < 3 || isempty(populationSize), populationSize=60; end
if nargin < 4 || isempty(nGenerations), nGenerations=200; end
if nargin < 5 || isempty(crossoverProb), crossoverProb=0.8; end
if nargin < 6 || isempty(mutationProb), mutationProb=1/nGenes; end
if nargin < 7 || isempty(bounds), bounds=[zeros(1,nGenes); ones(1,nGenes)]; end
if nargin < 8 || isempty(tournamentSize), tournamentSize=3; end
if nargin < 9 || isempty(eliteCount), eliteCount=2; end
if nargin < 10 || isempty(maximize), maximize=true; end
validateattributes(nGenes,{'numeric'},{'scalar','integer','positive'});
validateattributes(populationSize,{'numeric'},{'scalar','integer','>=',2});
validateattributes(nGenerations,{'numeric'},{'scalar','integer','positive'});
validateattributes(crossoverProb,{'numeric'},{'scalar','>=',0,'<=',1});
validateattributes(mutationProb,{'numeric'},{'scalar','>=',0,'<=',1});
validateattributes(tournamentSize,{'numeric'},{'scalar','integer','positive'});
validateattributes(eliteCount,{'numeric'},{'scalar','integer','>=',1,'<',populationSize});
if ~isa(objective,'function_handle'), error('objective must be a function handle.'); end
if ~isequal(size(bounds),[2,nGenes]) || any(~isfinite(bounds(:))) || any(bounds(1,:)>=bounds(2,:))
    error('bounds must be a finite 2-by-nGenes matrix with lower < upper.');
end
if ~isscalar(maximize), error('maximize must be a scalar logical value.'); end
direction=1; if ~maximize, direction=-1; end
population=bounds(1,:)+rand(populationSize,nGenes).*(bounds(2,:)-bounds(1,:));
history=zeros(nGenerations+1,1);
for generation=1:nGenerations
    values=evaluatePopulation(objective,population);
    [~,order]=sort(direction*values,'descend');
    population=population(order,:); values=values(order);
    history(generation)=values(1);
    nextPopulation=population(1:eliteCount,:);
    while size(nextPopulation,1)<populationSize
        i1=tournament(direction*values,tournamentSize); i2=tournament(direction*values,tournamentSize);
        parent1=population(i1,:); parent2=population(i2,:);
        child1=parent1; child2=parent2;
        if nGenes>1 && rand<crossoverProb
            cut=randi([1,nGenes-1]);
            child1(cut+1:end)=parent2(cut+1:end);
            child2(cut+1:end)=parent1(cut+1:end);
        end
        for childIndex=1:2
            if childIndex==1, child=child1; else, child=child2; end
            mask=rand(1,nGenes)<mutationProb;
            child(mask)=bounds(1,mask)+rand(1,sum(mask)).*(bounds(2,mask)-bounds(1,mask));
            nextPopulation(end+1,:)=child; %#ok<AGROW>
            if size(nextPopulation,1)==populationSize, break; end
        end
    end
    population=nextPopulation;
end
values=evaluatePopulation(objective,population);
[~,bestIndex]=max(direction*values);
bestSolution=population(bestIndex,:); bestValue=values(bestIndex);
history(end)=bestValue;
end

function values=evaluatePopulation(objective,population)
values=zeros(size(population,1),1);
for k=1:size(population,1)
    value=objective(population(k,:));
    if ~isnumeric(value) || ~isscalar(value) || ~isfinite(value)
        error('Objective must return one finite numeric scalar per candidate.');
    end
    values(k)=value;
end
end

function index=tournament(values,tournamentSize)
indices=randi(numel(values),[tournamentSize,1]);
[~,winner]=max(values(indices));
index=indices(winner);
end
