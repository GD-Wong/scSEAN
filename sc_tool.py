from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
import torch
from torch.autograd import Variable
from torch.utils.tensorboard import SummaryWriter
import argparse
import os
import datetime
import sys
import timeit
import gc
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import dataload
import model
import utils


matplotlib.use('Agg')

parser = argparse.ArgumentParser()
parser.add_argument('--run_mode', type=str, default='train', help='train or encode')
parser.add_argument("--n_cpu", type=int, default=5, help="number of cpu threads to use during batch encode")
parser.add_argument('--project_name', type=str, default="my_project", help='project name')
parser.add_argument("--batch_size", type=int, default=100, help="size of the batches")
parser.add_argument("--anndata_file", type=str, default="singlecell.h5ad", help="path of anndata(h5ad file)")
parser.add_argument("--test_file", type=str, default="test.h5ad", help="path of test data file")
parser.add_argument("--sim_file", type=str, default="sim.h5ad", help="path of simulate data file")
# 训练参数
parser.add_argument('--epoch', type=int, default=0, help="epoch to start training from")
parser.add_argument("--n_epochs", type=int, default=5, help="number of epochs of training")
parser.add_argument("--lr", type=float, default=0.0001, help="adam: learning rate")
parser.add_argument("--b1", type=float, default=0.9, help="adam: decay of first order momentum of gradient")
parser.add_argument("--b2", type=float, default=0.999, help="adam: decay of first order momentum of gradient")
parser.add_argument("--temperature", type=float, default=1.0, help="temperature of classify training(softmax)")
parser.add_argument("--decay_epoch", type=int, default=3, help="epoch from which to start lr decay(< n_epochs)")
parser.add_argument("--checkpoint_interval", type=int, default=-1, help="interval between saving model checkpoints")
parser.add_argument("--head_num", type=int, default=1, help="head number in multi head attention model")
parser.add_argument("--auto_encoder_model", type=str, default=None, help="pretrained encoder path")
opt = parser.parse_args()

save_path = "/public2022/huangguanda/ST/sc_tool/save"
def pre_train():
    data_loader = DataLoader(
        dataload.AnnDataLoader(in_file = opt.anndata_file),
        batch_size=opt.batch_size,
        shuffle = True,
        num_workers = opt.n_cpu
    )
    max_step = opt.n_epochs * len(data_loader)
    os.makedirs("%s/%s" % (save_path, opt.project_name), exist_ok=True)
    input_shape = data_loader.dataset.input.shape[1]
    module = model.GeneratorAE(input_size=input_shape)
    #module = model.GeneratorResAE(input_size = input_shape)
    criterion = torch.nn.MSELoss()
    if torch.cuda.is_available():
        module = module.cuda()
        criterion = criterion.cuda()
    if opt.epoch != 0:
        resume_point = torch.load("%s/%s/checkpoint" % (save_path, opt.project_name))
        module.load_state_dict(torch.load("%s/%s/G_st2sc_%d.pth" % (save_path, opt.project_name, opt.epoch)))
        step = resume_point['step']
    else:
        step = 0
        module.apply(utils.weights_init_normal)
    optimizer = torch.optim.Adam(module.parameters(), lr=opt.lr, betas=(opt.b1, opt.b2))
    #if opt.epoch != 0:
        #optimizer.load_state_dict(resume_point['optimizer'])
    #lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=utils.LambdaLR(opt.n_epochs, opt.epoch,opt.decay_epoch).step)
    #lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.1)
    #lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=utils.LambdaFindLR(opt.lr, 1, max_step).step)
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, eps = 1e-8, patience=5)
    # 保存输入参数
    arg_file = open("%s/%s/parser.txt" % (save_path, opt.project_name), "w")
    for k in list(vars(opt).keys()):
        arg_file.write("%s: %s\n" % (k, vars(opt)[k]))
    arg_file.close()
    prev_time = timeit.default_timer()
    writer = SummaryWriter(save_path + "/" + opt.project_name)
    writer.add_text("Project", opt.project_name, 0)
    beta = 0.98
    avg_loss = 0.
    for epoch in range(opt.epoch+1, opt.n_epochs+1):
        gc.collect()
        torch.cuda.empty_cache()
        epoch_sum_loss = 0.
        for i,target in  enumerate(data_loader):
            step += 1
            count_target = Variable(target).cuda()
            target_input = utils.normalize_torch(count_target, scalefactor=10000, log_flag=True)
            module.train()
            loss = criterion(module(target_input), target_input)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batches_left = max_step - step
            time_left = datetime.timedelta(seconds=batches_left * (timeit.default_timer() - prev_time))
            sys.stdout.write(
                "\r[Epoch %d/%d] [Batch %d/%d] [loss: %g] [lr: %g]ETA: %s \n"
                % (
                    epoch,
                    opt.n_epochs,
                    i,
                    len(data_loader),
                    loss,
                    optimizer.state_dict()['param_groups'][0]['lr'],
                    time_left,
                )
            )
            sys.stdout.flush()
            # 平滑化损失
            avg_loss = beta * avg_loss + (1 - beta) * loss.item()
            smoothed_loss = avg_loss / (1 - beta ** step)
            epoch_sum_loss += smoothed_loss
            writer.add_scalar("loss/smoothed loss", smoothed_loss, step)
            writer.add_scalar("loss/true loss", loss, step)
            writer.add_scalar("learning rate", optimizer.state_dict()['param_groups'][0]['lr'], step)
            ##lr_scheduler.step()
            prev_time = timeit.default_timer()
        if opt.decay_epoch!=-1 and epoch>opt.decay_epoch:
            epoch_avg_loss = epoch_sum_loss/ len(data_loader)
            lr_scheduler.step(epoch_avg_loss)
        if opt.checkpoint_interval != -1 and epoch % opt.checkpoint_interval == 0:
            torch.save(module.state_dict(), "%s/%s/G_st2sc_%d.pth" % (save_path, opt.project_name, epoch))
            # 记录检查点状态
            checkpoint = {
                'epoch': epoch,
                'step': step,
                'optimizer': optimizer.state_dict()
            }
            torch.save(checkpoint, "%s/%s/checkpoint" % (save_path, opt.project_name))
    writer.close()


def test(input_dataloader, encoder, classifier, l_dict):
    encoder.eval()
    classifier.eval()
    all_pred = torch.tensor([], dtype=int)
    for i, source in enumerate(input_dataloader):
        source_input = Variable(source).cuda()
        probs = classifier(encoder.encode(source_input))
        pred = probs.argmax(dim=1)
        pred_cpu = pred.cpu()
        all_pred = torch.hstack((all_pred, pred_cpu))
    test_label = np.array(input_dataloader.dataset.obs.cell_type)
    pred_result = np.array(utils.label_int_to_str(all_pred, l_dict))
    label_lst = ["Naive B", "Memory B", "Follicular B", "Plasma",
                 "PCV", "Arterial", "Angiogenic", "Lymphatic End", "Capillary",
                 "Epi", "myCAF", "iCAF", "Pericyte",
                 "Monocyte", "TAM", "cDC2", "cDC1", "pDC", "mature cDC", "Mast", "Neutrophil",
                 "CD8+Tem", "CD8+Tcm", "CD8+Tn", "CD8+Tex", "CD8+Tc",
                 "CD4+Tem", "CD4+Tcm", "CD4+Tn", "CD4+Tex", "Treg", "Th",
                 "NK", "NKT", "gamma delta T", "MAIT"]
    prec = (test_label == pred_result).sum()/len(test_label)
    cm = confusion_matrix(y_true=list(test_label), y_pred=list(pred_result), labels=label_lst, normalize='true')
    fig = plt.figure(figsize=(10,10), dpi = 200)
    sns.heatmap(cm, fmt = '.2g', cmap = "Blues", annot = True, cbar = False, xticklabels=label_lst, yticklabels=label_lst, annot_kws = {"fontsize":4})
    plt.xticks(fontsize = 12)
    plt.yticks(fontsize = 12)
    return prec, fig



def train():
    #dataloader调试格式
    data_loader = DataLoader(
        dataload.AnnDataLoader(in_file=opt.anndata_file, obs_name="cell_type", return_label=True),
        batch_size=opt.batch_size,
        shuffle=True,
        num_workers=5
    )
    test_dataloader = DataLoader(
        dataload.InputLoader(input_file=opt.test_file, ref_file=opt.anndata_file, norm_flag=True, dropout_flag=False),
        batch_size=opt.batch_size,
        shuffle=False,
        num_workers=opt.n_cpu
    )
    sim_dataloader = DataLoader(
        dataload.InputLoader(input_file=opt.sim_file, ref_file=opt.anndata_file, norm_flag=True, dropout_flag=False),
        batch_size=opt.batch_size,
        shuffle=False,
        num_workers=opt.n_cpu
    )
    max_step = opt.n_epochs * len(data_loader)
    step = 0
    os.makedirs("%s/%s/predictor/" % (save_path, opt.project_name), exist_ok=True)
    #保存字典
    dictionary = data_loader.dataset.dict
    np.save("%s/%s/predictor/dictionary.npy" % (save_path, opt.project_name), dictionary)
    input_shape = data_loader.dataset.input.shape[1]
    module = model.GeneratorAE(input_size=input_shape)
    #module = model.GeneratorResAE(input_size=input_shape)
    module.load_state_dict(torch.load(opt.auto_encoder_model))
    #注释模型
    cell_type_num = set(data_loader.dataset.label).__len__()
    #predictor = model.SENet(input_shape=2048, output_shape=cell_type_num)
    predictor = model.SEFFNet(input_shape=2048, output_shape=cell_type_num)
    predictor.apply(utils.weights_init_normal)
    reconstruct_criterion = torch.nn.MSELoss()
    classify_criterion = utils.LabelSmoothingLoss(classes=cell_type_num, smoothing=0.1, temperature=opt.temperature)
    if torch.cuda.is_available():
        module = module.cuda()
        predictor = predictor.cuda()
        reconstruct_criterion = reconstruct_criterion.cuda()
        classify_criterion = classify_criterion.cuda()
    optimizer = torch.optim.Adam(list(module.parameters())+list(predictor.parameters()), lr=opt.lr, betas=(opt.b1, opt.b2))
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, eps=1e-8, patience=5)
    arg_file = open("%s/%s/predictor/parser.txt" % (save_path, opt.project_name), "w")
    for k in list(vars(opt).keys()):
        arg_file.write("%s: %s\n" % (k, vars(opt)[k]))
    arg_file.close()
    prev_time = timeit.default_timer()
    writer = SummaryWriter(save_path + "/" + opt.project_name+"/predictor")
    writer.add_text("Project", opt.project_name, 0)
    beta = 0.98
    avg_classify_loss = 0.
    avg_reconstruct_loss = 0.
    avg_loss = 0.
    precision_test, cm_heatmap_test = test(test_dataloader, module, predictor, dictionary)
    precision_sim, cm_heatmap_sim = test(sim_dataloader, module, predictor, dictionary)
    writer.add_figure("init_confusion_heatmap_test", cm_heatmap_test, 0)
    writer.add_figure("init_confusion_heatmap_sim", cm_heatmap_sim, 0)

    for epoch in range(opt.epoch+1, opt.n_epochs+1):
        epoch_sum_loss = 0.
        sum_prec = 0.
        for i,(source, label) in enumerate(data_loader):
            step += 1
            # count_data，还原目标为norm_source,输入dropout后标准化了的source_input作为训练输入, target_input为标准化后的target输入
            count_source = Variable(source).cuda()
            source_input = utils.normalize_torch(count_source, scalefactor=10000, log_flag=True)
            label_int = torch.squeeze(torch.LongTensor(label).cuda())
            module.train()
            predictor.train()
            reconstruct_loss = reconstruct_criterion(module(source_input), source_input)
            prob = predictor(module.encode(source_input))
            classify_loss = classify_criterion(prob, label_int)
            prec = (prob.argmax(dim=1) == label_int).sum()/len(label_int)
            sum_prec+=prec
            loss = 0.1*reconstruct_loss+0.9*classify_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            batches_left = max_step - step
            time_left = datetime.timedelta(seconds=batches_left * (timeit.default_timer() - prev_time))
            sys.stdout.write(
                "\r[Epoch %d/%d] [Batch %d/%d] [loss: %g rec_loss: %g cls_loss: %g][precision: %g] [lr: %g]ETA: %s \n"
                % (
                    epoch,
                    opt.n_epochs,
                    i,
                    len(data_loader),
                    loss,
                    reconstruct_loss,
                    classify_loss,
                    prec,
                    optimizer.state_dict()['param_groups'][0]['lr'],
                    time_left,
                )
            )
            sys.stdout.flush()
            #损失平滑化及其统计
            avg_reconstruct_loss = beta * avg_reconstruct_loss + (1 - beta) * reconstruct_loss.item()
            smoothed_reconstruct_loss = avg_reconstruct_loss / (1 - beta ** step)
            avg_classify_loss = beta * avg_classify_loss + (1 - beta) * classify_loss.item()
            smoothed_classify_loss = avg_classify_loss / (1 - beta ** step)
            avg_loss = beta * avg_loss + (1 - beta) * loss.item()
            smoothed_loss = avg_loss / (1 - beta ** step)
            epoch_sum_loss += smoothed_loss
            writer.add_scalar("smoothed loss/reconstruct", smoothed_reconstruct_loss, step)
            writer.add_scalar("smoothed loss/classify", smoothed_classify_loss, step)
            writer.add_scalar("smoothed loss/loss", smoothed_loss, step)
            writer.add_scalar("true loss/reconstruct", reconstruct_loss, step)
            writer.add_scalar("true loss/classify", classify_loss, step)
            writer.add_scalar("true loss/loss", loss, step)
            writer.add_scalar("learning rate", optimizer.state_dict()['param_groups'][0]['lr'], step)
            prev_time = timeit.default_timer()
        writer.add_scalar("train_precision", sum_prec/len(data_loader), epoch)
        if opt.decay_epoch != -1 and epoch > opt.decay_epoch:
            epoch_avg_loss = epoch_sum_loss / len(data_loader)
            lr_scheduler.step(epoch_avg_loss)
        if opt.checkpoint_interval != -1 and epoch % opt.checkpoint_interval == 0:
            torch.save(module.state_dict(), "%s/%s/predictor/ae_%d.pth" % (save_path, opt.project_name, epoch))
            torch.save(predictor.state_dict(), "%s/%s/predictor/predictor_%d.pth" % (save_path, opt.project_name, epoch))
            precision_test, cm_heatmap_test = test(test_dataloader, module, predictor, dictionary)
            precision_sim, cm_heatmap_sim = test(sim_dataloader, module, predictor, dictionary)
            writer.add_scalar("precision/test", precision_test, epoch)
            writer.add_scalar("precision/simulate", precision_sim, epoch)
            writer.add_figure("test/confusion_heatmap", cm_heatmap_test, epoch)
            writer.add_figure("simulate/confusion_heatmap", cm_heatmap_sim, epoch)
    writer.close()


    
if __name__ == '__main__':
    if opt.run_mode == "pre_train":
        pre_train()
    elif opt.run_mode == "train":
        train()