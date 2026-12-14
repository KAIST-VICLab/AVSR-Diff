gt_root = '../datasets/REDS4/GT';
save_root = '../datasets/REDS4/LR';
scales = [2, 2.5, 3.25, 3.5, 4, 6, 8];

seqs = dir(gt_root);
seqs = seqs([seqs.isdir] & ~startsWith({seqs.name}, '.'));
for scale = scales
    for i = 1:numel(seqs)
        out_dir = fullfile(save_root, sprintf('X%g', scale), seqs(i).name);
        if ~exist(out_dir, 'dir'), mkdir(out_dir); end
        imgs = dir(fullfile(gt_root, seqs(i).name, '*.png'));
        for k = 1:numel(imgs)
            img = im2double(imread(fullfile(imgs(k).folder, imgs(k).name)));
            imwrite(imresize(img, 1 / scale, 'bicubic'), fullfile(out_dir, imgs(k).name));
        end
    end
end
