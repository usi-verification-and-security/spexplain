function import_onnx_networks(modelsDir, outDir)
% import_onnx_networks - imports the CNN models of SpExplAIn in the ONNX
%    format by CORA (neuralNetwork/readONNXNetwork) into networks of CORA
%    in .mat files, for the application compiled by build_cora_explain,
%    which cannot import ONNX itself (the importer of the Deep Learning
%    Toolbox needs the libraries of its ONNX support package)
%
% Syntax:
%    import_onnx_networks(modelsDir, outDir)
%
% Inputs:
%    modelsDir - char, the models of SpExplAIn (data/models), of which
%       <name>/cnn/<id>.onnx are imported, with the input [1,C,H,W]
%    outDir - char, output directory
%
% Outputs:
%    - (outDir/<name>/cnn/<id>.mat with the network of CORA as the variable
%       nn, read by cora_explain_dataset)
%
% Other m-files required: none
% Subfunctions: none
% MAT-files required: none
%
% See also: build_cora_explain, cora_explain_dataset

% Authors:       Tomas Kolarik
% Written:       29-December-2026
% Last update:   ---
% Last revision: ---

% ------------------------------ BEGIN CODE -------------------------------

files = dir(fullfile(modelsDir,'*','cnn','*.onnx'));
if isempty(files)
    error("No CNN models in %s", modelsDir);
end

for i = 1:numel(files)
    file = fullfile(files(i).folder,files(i).name);
    [~,id] = fileparts(files(i).name);
    % <name>/cnn
    [nameDir,cnnDir] = fileparts(files(i).folder);
    [~,name] = fileparts(nameDir);
    rel = fullfile(name,cnnDir);
    matDir = fullfile(outDir,rel);
    if ~isfolder(matDir)
        mkdir(matDir);
    end

    nn = neuralNetwork.readONNXNetwork(file,false,'BCSS'); %#ok<NASGU>
    save(fullfile(matDir,[id '.mat']),'nn');
    fprintf("Imported: %s\n",fullfile(rel,files(i).name));
end

end


% ------------------------------ END OF CODE ------------------------------
