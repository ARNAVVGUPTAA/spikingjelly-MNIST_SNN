import os
import time
import argparse
import sys
import datetime
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
from torch.cuda import amp
from torch.utils.tensorboard import SummaryWriter
import torchvision
import numpy as np
import matplotlib.pyplot as plt

from spikingjelly.activation_based import neuron, encoding, functional, surrogate, layer


class SNN(nn.Module):
    def __init__(self, tau):
        super().__init__()

        self.layer = nn.Sequential(
            layer.Flatten(),
            layer.Linear(28 * 28, 10, bias=False),
            neuron.LIFNode(tau=tau, surrogate_function=surrogate.ATan()),
        )

    def forward(self, x: torch.Tensor):
        return self.layer(x)

def main():
    '''
    Rewritten script to train an SNN on MNIST, plot accuracy, and export
    all hardware-relevant parameters to a CSV file.
    '''
    parser = argparse.ArgumentParser(description='LIF MNIST Training with Plotting and CSV Export')
    parser.add_argument('-T', default=40, type=int, help='simulating time-steps')
    parser.add_argument('-device', default='cuda:0', help='device')
    parser.add_argument('-b', default=128, type=int, help='batch size')
    parser.add_argument('-epochs', default=5, type=int, metavar='N',
                        help='number of total epochs to run')
    parser.add_argument('-j', default=4, type=int, metavar='N',
                        help='number of data loading workers (default: 4)')
    parser.add_argument('-data-dir', default='./mnist_data', type=str, help='root dir of MNIST dataset')
    parser.add_argument('-out-dir', type=str, default='./dev/mnist/logs', help='root dir for saving logs and checkpoint')
    parser.add_argument('-resume', type=str, help='resume from the checkpoint path')
    parser.add_argument('-amp', action='store_true', help='automatic mixed precision training')
    parser.add_argument('-opt', type=str, choices=['sgd', 'adam'], default='adam', help='use which optimizer. SGD or Adam')
    parser.add_argument('-lr', default=1e-3, type=float, help='learning rate')
    parser.add_argument('-tau', default=1.4427, type=float, help='parameter tau of LIF neuron')

    args = parser.parse_args()
    print(args)
    
    # Check for CUDA availability
    if not torch.cuda.is_available():
        print("CUDA not available, switching to CPU.")
        args.device = 'cpu'


    net = SNN(tau=args.tau)
    print(net)
    net.to(args.device)

    # --- Data Loading ---
    # The code will download the dataset if not found in the specified directory.
    print(f'Using data directory: {args.data_dir}')
    train_dataset = torchvision.datasets.MNIST(
        root=args.data_dir,
        train=True,
        transform=torchvision.transforms.ToTensor(),
        download=True
    )
    test_dataset = torchvision.datasets.MNIST(
        root=args.data_dir,
        train=False,
        transform=torchvision.transforms.ToTensor(),
        download=True
    )

    train_data_loader = data.DataLoader(
        dataset=train_dataset, batch_size=args.b, shuffle=True, drop_last=True,
        num_workers=args.j, pin_memory=True
    )
    test_data_loader = data.DataLoader(
        dataset=test_dataset, batch_size=args.b, shuffle=False, drop_last=False,
        num_workers=args.j, pin_memory=True
    )

    scaler = None
    if args.amp:
        scaler = amp.GradScaler()

    start_epoch = 0
    max_test_acc = -1

    optimizer = None
    if args.opt == 'adam':
        optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    else:
        raise NotImplementedError(args.opt)

    out_dir = os.path.join(args.out_dir, f'T{args.T}_b{args.b}_{args.opt}_lr{args.lr}_tau{args.tau}')
    if args.amp:
        out_dir += '_amp'
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
        print(f'Mkdir {out_dir}.')

    writer = SummaryWriter(out_dir, purge_step=start_epoch)

    encoder = encoding.PoissonEncoder()

    # Lists to store accuracy history for plotting
    train_acc_history = []
    test_acc_history = []

    for epoch in range(start_epoch, args.epochs):
        start_time = time.time()
        net.train()
        train_loss = 0
        train_acc = 0
        train_samples = 0
        for img, label in train_data_loader:
            optimizer.zero_grad()
            img = img.to(args.device)
            label = label.to(args.device)
            label_onehot = F.one_hot(label, 10).float()

            if scaler is not None:
                with amp.autocast():
                    out_fr = 0.
                    for t in range(args.T):
                        encoded_img = encoder(img)
                        out_fr += net(encoded_img)
                    out_fr = out_fr / args.T
                    loss = F.mse_loss(out_fr, label_onehot)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                out_fr = 0.
                for t in range(args.T):
                    encoded_img = encoder(img)
                    out_fr += net(encoded_img)
                out_fr = out_fr / args.T
                loss = F.mse_loss(out_fr, label_onehot)
                loss.backward()
                optimizer.step()

            train_samples += label.numel()
            train_loss += loss.item() * label.numel()
            train_acc += (out_fr.argmax(1) == label).float().sum().item()
            functional.reset_net(net)

        train_time = time.time()
        train_speed = train_samples / (train_time - start_time)
        train_loss /= train_samples
        train_acc /= train_samples
        train_acc_history.append(train_acc)

        writer.add_scalar('train_loss', train_loss, epoch)
        writer.add_scalar('train_acc', train_acc, epoch)

        net.eval()
        test_loss = 0
        test_acc = 0
        test_samples = 0
        with torch.no_grad():
            for img, label in test_data_loader:
                img = img.to(args.device)
                label = label.to(args.device)
                label_onehot = F.one_hot(label, 10).float()
                out_fr = 0.
                for t in range(args.T):
                    encoded_img = encoder(img)
                    out_fr += net(encoded_img)
                out_fr = out_fr / args.T
                loss = F.mse_loss(out_fr, label_onehot)

                test_samples += label.numel()
                test_loss += loss.item() * label.numel()
                test_acc += (out_fr.argmax(1) == label).float().sum().item()
                functional.reset_net(net)
        
        test_time = time.time()
        test_speed = test_samples / (test_time - train_time)
        test_loss /= test_samples
        test_acc /= test_samples
        test_acc_history.append(test_acc)
        
        writer.add_scalar('test_loss', test_loss, epoch)
        writer.add_scalar('test_acc', test_acc, epoch)

        if test_acc > max_test_acc:
            max_test_acc = test_acc
            checkpoint = {
                'net': net.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'max_test_acc': max_test_acc
            }
            torch.save(checkpoint, os.path.join(out_dir, 'checkpoint_max.pth'))

        print(f'Epoch {epoch}: Train Acc={train_acc:.4f}, Test Acc={test_acc:.4f}, Max Test Acc={max_test_acc:.4f}')

    print("Training complete.")

    # --- 1. GENERATE AND SAVE ACCURACY PLOT ---
    print("Generating accuracy plot...")
    plt.figure(figsize=(10, 5))
    plt.plot(train_acc_history, label='Training Accuracy')
    plt.plot(test_acc_history, label='Testing Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('SNN Training and Testing Accuracy Over Epochs')
    plt.legend()
    plt.grid(True)
    plot_path = os.path.join(out_dir, 'accuracy_plot.png')
    plt.savefig(plot_path)
    print(f"Accuracy plot saved to {plot_path}")
    plt.close()


    # --- 2. EXTRACT PARAMETERS AND SAVE TO CSV FOR HARDWARE IMPLEMENTATION ---
    print("Saving neuron parameters and weights to CSV...")
    # Get the trained weights from the linear layer
    weights = net.layer[1].weight.detach().cpu().numpy() # Shape: (10, 784)

    # Get parameters from the LIF Neuron layer
    lif_neuron_layer = net.layer[2]
    
    # Neuron parameters (same for all 10 output neurons in this layer)
    v_threshold = lif_neuron_layer.v_threshold
    v_reset = lif_neuron_layer.v_reset if lif_neuron_layer.v_reset is not None else 0.0 # handle None case
    tau = lif_neuron_layer.tau.item() if hasattr(lif_neuron_layer.tau, 'item') else lif_neuron_layer.tau
    
    # Calculate the membrane potential decay factor (beta)
    # The discrete-time update equation for voltage is V(t+1) = V(t) * decay_factor + I(t)
    # In SpikingJelly, decay_factor = exp(-dt/tau), and dt is assumed to be 1.0
    beta = np.exp(-1.0 / tau)

    # Create a DataFrame to hold all parameters
    num_neurons = weights.shape[0]
    data_for_df = {
        'neuron_index': np.arange(num_neurons),
        'threshold': [v_threshold] * num_neurons,
        'reset_voltage': [v_reset] * num_neurons,
        'tau': [tau] * num_neurons,
        'beta_decay_factor': [beta] * num_neurons
    }
    
    # Create DataFrame for parameters and weights separately, then concatenate
    param_df = pd.DataFrame(data_for_df)
    weight_df = pd.DataFrame(weights, columns=[f'w_in_{i}' for i in range(weights.shape[1])])
    
    # Combine into a single DataFrame
    final_df = pd.concat([param_df, weight_df], axis=1)

    # Save to CSV
    csv_path = os.path.join(out_dir, 'neuron_parameters_and_weights.csv')
    final_df.to_csv(csv_path, index=False)
    print(f"All parameters and weights for hardware implementation saved to {csv_path}")


if __name__ == '__main__':
    main()