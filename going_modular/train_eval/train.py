import torch
from torch.nn import Module
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.utils.tensorboard import SummaryWriter

from ..metrics.roc_auc import compute_auc, gather_data, compute_auc_from_data
from ..metrics.centroid_metrics import compute_centroid_metrics
from ..metrics.open_set import evaluate_open_set
from ..utils.metrics import ProgressMeter
from ..utils.MultiMetricEarlyStopping import MultiMetricEarlyStopping
from ..utils.ModelCheckPoint import ModelCheckpoint
import os

# Đặt seed toàn cục
seed = 42
torch.manual_seed(seed)


def fit(
    conf: dict,
    start_epoch: int,
    model: Module,
    train_dataloader: DataLoader,
    test_dataloader: DataLoader,
    criterion: Module,
    optimizer: Optimizer,
    scheduler,
    early_stopping: MultiMetricEarlyStopping,
    model_checkpoint: ModelCheckpoint,
    probe_dataloader: DataLoader = None,
    gallery_dataloader: DataLoader = None,
    open_set_kwargs: dict = None,
    val_dataloader: DataLoader = None,
):
    log_dir = os.path.abspath(conf['experiment_dir'] + '/logs')
    writer = SummaryWriter(log_dir=log_dir)
    device = conf['device']
    open_set_kwargs = open_set_kwargs or {}
    if val_dataloader is None:
        print("[warn] Không truyền val_dataloader, dùng test_dataloader làm validation (hành vi cũ).")
        val_dataloader = test_dataloader

    best_metric_key = conf.get('best_metric')
    if best_metric_key is None:
        if early_stopping is not None and early_stopping.monitor_keys:
            best_metric_key = early_stopping.monitor_keys[0]
        else:
            best_metric_key = 'verification_auc'
    best_metric_mode = conf.get(
        'best_metric_mode',
        'min' if best_metric_key in ('eer', 'loss') else 'max',
    )
    best_metric_value = -float('inf') if best_metric_mode == 'max' else float('inf')
    best_epoch = None
    best_checkpoint_path = os.path.join(conf['experiment_dir'], 'best_model.pth')

    # Đảm bảo model và optimizer state cùng device.
    # Khi resume, optimizer.load_state_dict có thể cast state về device của parameter
    # lúc load (thường CPU), sau đó model.to(cuda) sẽ gây lỗi lệch device ở optimizer.step().
    model.to(device)
    if hasattr(optimizer, "state"):
        for state in optimizer.state.values():
            for k, v in state.items():
                if torch.is_tensor(v):
                    state[k] = v.to(device)
    
    for epoch in range(start_epoch, conf['epochs']):
        
        (   
            train_loss,
            train_loss_id,
            train_loss_gender,
            train_loss_da_gender,
            train_loss_emotion,
            train_loss_da_emotion,
            train_loss_pose,
            train_loss_da_pose,
            train_loss_facial_hair,
            train_loss_da_facial_hair,
            train_loss_spectacles,
            train_loss_da_spectacles
        ) = train_epoch(train_dataloader, model, criterion, optimizer, device)
        
        (   
            val_loss_gender,
            val_loss_da_gender,
            val_loss_emotion,
            val_loss_da_emotion,
            val_loss_pose,
            val_loss_da_pose,
            val_loss_facial_hair,
            val_loss_da_facial_hair,
            val_loss_spectacles,
            val_loss_da_spectacles
        ) = test_epoch(val_dataloader, model, criterion, device)
        
        train_auc = compute_auc(train_dataloader, model, device)
        train_gender_auc = train_auc['gender']
        train_spectacles_auc = train_auc['spectacles']
        train_facial_hair_auc = train_auc['facial_hair']
        train_pose_auc = train_auc['pose']
        train_emotion_auc = train_auc['emotion']
        train_id_cosine_auc = train_auc['id_cosine']
        train_id_euclidean_auc = train_auc['id_euclidean']
        
        val_data = gather_data(val_dataloader, model, device)
        val_auc = compute_auc_from_data(val_data)
        val_gender_auc = val_auc['gender']
        val_spectacles_auc = val_auc['spectacles']
        val_facial_hair_auc = val_auc['facial_hair']
        val_pose_auc = val_auc['pose']
        val_emotion_auc = val_auc['emotion']
        val_id_cosine_auc = val_auc['id_cosine']
        val_id_euclidean_auc = val_auc['id_euclidean']
        # n_boot=0 trong training cho nhanh; chạy bootstrap CI ở evaluate_open_set cuối.
        val_centroid = compute_centroid_metrics(val_data, n_boot=0)
        val_centroid_margin = val_centroid['centroid_margin']
        
        # Log các giá trị vào TensorBoard
        writer.add_scalar('Loss/train', train_loss, epoch+1)
        
        writer.add_scalars(main_tag='Loss/gender', tag_scalar_dict={
            'train': train_loss_gender, 'val': val_loss_gender}, global_step=epoch+1)
        
        writer.add_scalars(main_tag='Loss/da_gender', tag_scalar_dict={
            'train': train_loss_da_gender, 'val': val_loss_da_gender}, global_step=epoch+1)
        
        writer.add_scalars(main_tag='Loss/spectacles', tag_scalar_dict={
            'train': train_loss_spectacles, 'val': val_loss_spectacles}, global_step=epoch+1)
        
        writer.add_scalars(main_tag='Loss/da_spectacles', tag_scalar_dict={
            'train': train_loss_da_spectacles, 'val': val_loss_da_spectacles}, global_step=epoch+1)
        
        writer.add_scalars(main_tag='Loss/facial_hair', tag_scalar_dict={
            'train': train_loss_facial_hair, 'val': val_loss_facial_hair}, global_step=epoch+1)
        
        writer.add_scalars(main_tag='Loss/da_facial_hair', tag_scalar_dict={
            'train': train_loss_da_facial_hair, 'val': val_loss_da_facial_hair}, global_step=epoch+1)
        
        writer.add_scalars(main_tag='Loss/pose', tag_scalar_dict={
            'train': train_loss_pose, 'val': val_loss_pose}, global_step=epoch+1)
        
        writer.add_scalars(main_tag='Loss/da_pose', tag_scalar_dict={
            'train': train_loss_da_pose, 'val': val_loss_da_pose}, global_step=epoch+1)
        
        writer.add_scalars(main_tag='Loss/emotion', tag_scalar_dict={
            'train': train_loss_emotion, 'val': val_loss_emotion}, global_step=epoch+1)
        
        writer.add_scalars(main_tag='Loss/da_emotion', tag_scalar_dict={
            'train': train_loss_da_emotion, 'val': val_loss_da_emotion}, global_step=epoch+1)
        
        writer.add_scalars(main_tag='AUC/cosine', tag_scalar_dict={
            'train': train_id_cosine_auc, 'val': val_id_cosine_auc}, global_step=epoch+1)
        
        writer.add_scalars(main_tag='AUC/euclidean', tag_scalar_dict={
            'train': train_id_euclidean_auc, 'val': val_id_euclidean_auc}, global_step=epoch+1)

        writer.add_scalars(main_tag='AUC/gender', tag_scalar_dict={
            'train': train_gender_auc, 'val': val_gender_auc}, global_step=epoch+1)
        
        writer.add_scalars(main_tag='AUC/spectacles', tag_scalar_dict={
            'train': train_spectacles_auc, 'val': val_spectacles_auc}, global_step=epoch+1)
        
        writer.add_scalars(main_tag='AUC/facial_hair', tag_scalar_dict={
            'train': train_facial_hair_auc, 'val': val_facial_hair_auc}, global_step=epoch+1)
        
        writer.add_scalars(main_tag='AUC/pose', tag_scalar_dict={
            'train': train_pose_auc, 'val': val_pose_auc}, global_step=epoch+1)
        
        writer.add_scalars(main_tag='AUC/emotion', tag_scalar_dict={
            'train': train_emotion_auc, 'val': val_emotion_auc}, global_step=epoch+1)
        
        writer.add_scalar('Centroid/margin', val_centroid_margin, global_step=epoch+1)
        writer.add_scalar('Centroid/d_prime', val_centroid['d_prime'], global_step=epoch+1)
        writer.add_scalar('Centroid/fisher_ratio', val_centroid['fisher_ratio'], global_step=epoch+1)
        writer.add_scalar('Verification/eer', val_centroid['eer'], global_step=epoch+1)
        writer.add_scalar('Verification/auc', val_centroid['verification_auc'], global_step=epoch+1)
        for tar_key in ('tar_at_far_1e-2', 'tar_at_far_1e-3', 'tar_at_far_1e-4'):
            if tar_key in val_centroid:
                writer.add_scalar(f'EVT/{tar_key}', val_centroid[tar_key], global_step=epoch+1)
        
        train_metrics = {
            "loss": train_loss,
            "loss_id": train_loss_id,
            "loss_gender": train_loss_gender,
            "loss_da_gender": train_loss_da_gender,
            "loss_emotion": train_loss_emotion,
            "loss_da_emotion": train_loss_da_emotion,
            "loss_pose": train_loss_pose,
            "loss_da_pose": train_loss_da_pose,
            "loss_facial_hair": train_loss_facial_hair,
            "loss_da_facial_hair": train_loss_da_facial_hair,
            "loss_spectacles": train_loss_spectacles,
            "loss_da_spectacles": train_loss_da_spectacles,
            "auc_gender": train_gender_auc,
            "auc_spectacles": train_spectacles_auc,
            "auc_facial_hair": train_facial_hair_auc,
            "auc_pose": train_pose_auc,
            "auc_emotion": train_emotion_auc,
            "auc_id_cosine": train_id_cosine_auc,
            "auc_id_euclidean": train_id_euclidean_auc,
        }

        val_metrics = {
            "loss_gender": val_loss_gender,
            "loss_da_gender": val_loss_da_gender,
            "loss_emotion": val_loss_emotion,
            "loss_da_emotion": val_loss_da_emotion,
            "loss_pose": val_loss_pose,
            "loss_da_pose": val_loss_da_pose,
            "loss_facial_hair": val_loss_facial_hair,
            "loss_da_facial_hair": val_loss_da_facial_hair,
            "loss_spectacles": val_loss_spectacles,
            "loss_da_spectacles": val_loss_da_spectacles,
            "auc_gender": val_gender_auc,
            "auc_spectacles": val_spectacles_auc,
            "auc_facial_hair": val_facial_hair_auc,
            "auc_pose": val_pose_auc,
            "auc_emotion": val_emotion_auc,
            "auc_id_cosine": val_id_cosine_auc,
            "auc_id_euclidean": val_id_euclidean_auc,
            "centroid_margin": val_centroid_margin,
            "d_prime": val_centroid['d_prime'],
            "fisher_ratio": val_centroid['fisher_ratio'],
            "eer": val_centroid['eer'],
            "verification_auc": val_centroid['verification_auc'],
            "tar_at_far_1e-2": val_centroid.get('tar_at_far_1e-2'),
            "tar_at_far_1e-3": val_centroid.get('tar_at_far_1e-3'),
            "tar_at_far_1e-4": val_centroid.get('tar_at_far_1e-4'),
        }


        process = ProgressMeter(
            train_metrics=train_metrics,
            test_metrics=val_metrics,
            prefix=f"Epoch {epoch + 1}:"
        )

        process.display()
        model_checkpoint(
            model, optimizer, epoch + 1,
            metrics=val_metrics, scheduler=scheduler,
        )
        # Lưu checkpoint tốt nhất theo metric validation
        current_best = val_metrics.get(best_metric_key)
        if current_best is not None:
            improved = (
                current_best > best_metric_value
                if best_metric_mode == 'max'
                else current_best < best_metric_value
            )
            if improved:
                best_metric_value = current_best
                best_epoch = epoch + 1
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "model_state_dict": model.state_dict(),
                        "metrics": val_metrics,
                        "metric_key": best_metric_key,
                        "metric_value": current_best,
                    },
                    best_checkpoint_path,
                )
                print(
                    f"[best] epoch {epoch + 1}: {best_metric_key}={current_best:.4f} -> {best_checkpoint_path}"
                )

        if early_stopping:
            es_metric_map = {
                'cosine_auc': val_id_cosine_auc,
                'euclidean_auc': val_id_euclidean_auc,
                'centroid_margin': val_centroid_margin,
                'd_prime': val_centroid['d_prime'],
                'fisher_ratio': val_centroid['fisher_ratio'],
                'eer': val_centroid['eer'],
                'verification_auc': val_centroid['verification_auc'],
                'tar_at_far_1e-2': val_centroid.get('tar_at_far_1e-2'),
                'tar_at_far_1e-3': val_centroid.get('tar_at_far_1e-3'),
                'tar_at_far_1e-4': val_centroid.get('tar_at_far_1e-4'),
                'auc_gender': val_gender_auc,
                'auc_spectacles': val_spectacles_auc,
                'auc_facial_hair': val_facial_hair_auc,
                'auc_pose': val_pose_auc,
                'auc_emotion': val_emotion_auc,
            }
            
            es_values = [es_metric_map[k] for k in early_stopping.monitor_keys]
            early_stopping(es_values, model, epoch + 1)
        
            if early_stopping.early_stop:
                break
        
        scheduler.step(epoch)

    # Load best checkpoint theo validation để đánh giá cuối trên test
    if os.path.isfile(best_checkpoint_path):
        best_ckpt = torch.load(best_checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])
        print(
            f"[best] Dùng checkpoint tốt nhất theo val: epoch={best_ckpt.get('epoch')} "
            f"{best_ckpt.get('metric_key')}={best_ckpt.get('metric_value')}"
        )
    else:
        print(f"[best] Không có checkpoint tốt nhất ({best_checkpoint_path}); dùng model hiện tại cho test.")

    # Đánh giá cuối trên test (không dùng test để chọn checkpoint/early stopping)
    test_data = gather_data(test_dataloader, model, device)
    final_centroid = compute_centroid_metrics(
        test_data,
        n_boot=int(open_set_kwargs.get('n_boot', 1000)),
        seed=int(open_set_kwargs.get('seed', 42)),
    )
    print("\n=== CENTROID (final, 95% bootstrap CI) ===")
    for key in ('centroid_margin', 'd_prime', 'fisher_ratio', 'eer', 'verification_auc'):
        ci = final_centroid.get(f'{key}_ci')
        print(f"  {key}: {final_centroid[key]}  CI={ci}")
        writer.add_scalar(f'CentroidFinal/{key}', final_centroid[key], global_step=conf['epochs'])
        if ci is not None:
            writer.add_scalar(f'CentroidFinal/{key}_lo', ci[0], global_step=conf['epochs'])
            writer.add_scalar(f'CentroidFinal/{key}_hi', ci[1], global_step=conf['epochs'])

    open_set_results = None
    if probe_dataloader is not None and gallery_dataloader is not None:
        open_set_results = evaluate_open_set(
            model,
            probe_dataloader,
            gallery_dataloader,
            device,
            **open_set_kwargs,
        )
        print("\n=== OPEN-SET (probe/gallery) ===")
        for key, testue in open_set_results.items():
            print(f"  {key}: {testue}")
            if key != 'cmc' and isinstance(testue, (int, float)):
                writer.add_scalar(f'OpenSet/{key}', testue, global_step=conf['epochs'])

    writer.close()
    return {
        "centroid_final": final_centroid,
        "open_set": open_set_results,
    }

    
def train_epoch(
    train_dataloader: DataLoader, 
    model: Module, 
    criterion: Module, 
    optimizer: Optimizer, 
    device: str,
):
    model.to(device)
    model.train()

    train_loss = 0

    # Các biến lưu trữ tổng loss từng loại
    total_loss_id = 0
    total_loss_gender = 0
    total_loss_da_gender = 0
    total_loss_emotion = 0
    total_loss_da_emotion = 0
    total_loss_pose = 0
    total_loss_da_pose = 0
    total_loss_facial_hair = 0
    total_loss_da_facial_hair = 0
    total_loss_spectacles = 0
    total_loss_da_spectacles = 0

    for X, y in train_dataloader:
        X = X.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        logits = model(X)

        (
            total_loss, 
            loss_id, loss_gender, loss_da_gender, 
            loss_emotion, loss_da_emotion, 
            loss_pose, loss_da_pose, 
            loss_facial_hair, loss_da_facial_hair, 
            loss_spectacles, loss_da_spectacles
        ) = criterion(logits, y)

        total_loss.backward()

        # Đảm bảo optimizer state cùng device với tham số trước khi step.
        # Cần thiết khi resume checkpoint được load trên CPU rồi model chuyển sang CUDA.
        if hasattr(optimizer, "state"):
            for state in optimizer.state.values():
                for k, v in state.items():
                    if torch.is_tensor(v) and v.device != torch.device(device):
                        state[k] = v.to(device)

        optimizer.step()

        train_loss += total_loss.item()

        # Cộng dồn các giá trị loss riêng biệt
        total_loss_id += loss_id.item()
        total_loss_gender += loss_gender.item()
        total_loss_da_gender += loss_da_gender.item()
        total_loss_emotion += loss_emotion.item()
        total_loss_da_emotion += loss_da_emotion.item()
        total_loss_pose += loss_pose.item()
        total_loss_da_pose += loss_da_pose.item()
        total_loss_facial_hair += loss_facial_hair.item()
        total_loss_da_facial_hair += loss_da_facial_hair.item()
        total_loss_spectacles += loss_spectacles.item()
        total_loss_da_spectacles += loss_da_spectacles.item()

    # Tính trung bình của từng loại loss
    num_batches = len(train_dataloader)
    avg_train_loss = train_loss / num_batches
    avg_loss_id = total_loss_id / num_batches
    avg_loss_gender = total_loss_gender / num_batches
    avg_loss_da_gender = total_loss_da_gender / num_batches
    avg_loss_emotion = total_loss_emotion / num_batches
    avg_loss_da_emotion = total_loss_da_emotion / num_batches
    avg_loss_pose = total_loss_pose / num_batches
    avg_loss_da_pose = total_loss_da_pose / num_batches
    avg_loss_facial_hair = total_loss_facial_hair / num_batches
    avg_loss_da_facial_hair = total_loss_da_facial_hair / num_batches
    avg_loss_spectacles = total_loss_spectacles / num_batches
    avg_loss_da_spectacles = total_loss_da_spectacles / num_batches
    
    return (
        avg_train_loss,
        avg_loss_id,
        avg_loss_gender,
        avg_loss_da_gender,
        avg_loss_emotion,
        avg_loss_da_emotion,
        avg_loss_pose,
        avg_loss_da_pose,
        avg_loss_facial_hair,
        avg_loss_da_facial_hair,
        avg_loss_spectacles,
        avg_loss_da_spectacles,
    )


def test_epoch(
    test_dataloader: DataLoader, 
    model: Module, 
    criterion: Module, 
    device: str,
):
    model.to(device)
    model.eval()

    # Các biến lưu trữ tổng loss từng loại
    total_loss_gender = 0
    total_loss_da_gender = 0
    total_loss_emotion = 0
    total_loss_da_emotion = 0
    total_loss_pose = 0
    total_loss_da_pose = 0
    total_loss_facial_hair = 0
    total_loss_da_facial_hair = 0
    total_loss_spectacles = 0
    total_loss_da_spectacles = 0

    with torch.no_grad():
        for X, y in test_dataloader:
            X = X.to(device)
            y = y.to(device)

            logits = model(X)

            (
                total_loss, 
                loss_id, loss_gender, loss_da_gender, 
                loss_emotion, loss_da_emotion, 
                loss_pose, loss_da_pose, 
                loss_facial_hair, loss_da_facial_hair, 
                loss_spectacles, loss_da_spectacles
            ) = criterion(logits, y)


            # Cộng dồn các giá trị loss riêng biệt
            total_loss_gender += loss_gender.item()
            total_loss_da_gender += loss_da_gender.item()
            total_loss_emotion += loss_emotion.item()
            total_loss_da_emotion += loss_da_emotion.item()
            total_loss_pose += loss_pose.item()
            total_loss_da_pose += loss_da_pose.item()
            total_loss_facial_hair += loss_facial_hair.item()
            total_loss_da_facial_hair += loss_da_facial_hair.item()
            total_loss_spectacles += loss_spectacles.item()
            total_loss_da_spectacles += loss_da_spectacles.item()

    # Tính trung bình của từng loại loss
    num_batches = len(test_dataloader)
    avg_loss_gender = total_loss_gender / num_batches
    avg_loss_da_gender = total_loss_da_gender / num_batches
    avg_loss_emotion = total_loss_emotion / num_batches
    avg_loss_da_emotion = total_loss_da_emotion / num_batches
    avg_loss_pose = total_loss_pose / num_batches
    avg_loss_da_pose = total_loss_da_pose / num_batches
    avg_loss_facial_hair = total_loss_facial_hair / num_batches
    avg_loss_da_facial_hair = total_loss_da_facial_hair / num_batches
    avg_loss_spectacles = total_loss_spectacles / num_batches
    avg_loss_da_spectacles = total_loss_da_spectacles / num_batches

    # Trả về tất cả các loss dưới dạng tuple
    return (
        avg_loss_gender,
        avg_loss_da_gender,
        avg_loss_emotion,
        avg_loss_da_emotion,
        avg_loss_pose,
        avg_loss_da_pose,
        avg_loss_facial_hair,
        avg_loss_da_facial_hair,
        avg_loss_spectacles,
        avg_loss_da_spectacles,
    )
