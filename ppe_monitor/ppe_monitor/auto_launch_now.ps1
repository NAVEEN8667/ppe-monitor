$env:PATH = [System.Environment]::GetEnvironmentVariable("PATH","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("PATH","User")

# -- APPROVED REGION & RESOURCES -----------------------------------------------
$REGION        = "us-east-1"          # Quota approved in N. Virginia
$INSTANCE_TYPE = "g4dn.xlarge"        # NVIDIA T4 16GB GPU, 4 vCPU
$AMI_ID        = "ami-014b86ee22770837a"  # Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.13 (Amazon Linux 2023) 20260812
$KEY_NAME      = "ppe-training-key-v2"
$KEY_FILE      = "d:\edu\finalyr\praneetha\ppe_monitor\ppe-training-key-v2.pem"
$SG_NAME       = "ppe-training-sg"
$LOCAL_DIR     = "d:\edu\finalyr\praneetha\ppe_monitor"
$SSH_USER      = "ec2-user"           # Amazon Linux 2023

Write-Host "Polling to launch g4dn.xlarge in us-east-1..." -ForegroundColor Cyan
$attempt = 0; $launched = $false
while (-not $launched) {
    $attempt++; $timestamp = Get-Date -Format "HH:mm:ss"
    $result = aws ec2 run-instances `
        --image-id $AMI_ID `
        --instance-type $INSTANCE_TYPE `
        --key-name $KEY_NAME `
        --security-groups $SG_NAME `
        --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=60,VolumeType=gp3}" `
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=ppe-yolo-training}]" `
        --region $REGION `
        --query "Instances[0].InstanceId" `
        --output text 2>&1
    if ($result -match "^i-") {
        $INSTANCE_ID = $result.Trim()
        Write-Host "[$timestamp] #$attempt - LAUNCHED! $INSTANCE_ID" -ForegroundColor Green
        Set-Content -Path "$LOCAL_DIR\.aws_instance_id.txt" -Value $INSTANCE_ID
        $launched = $true
    } elseif ($result -match "VcpuLimitExceeded") {
        Write-Host "[$timestamp] #$attempt - Quota not ready yet, retrying in 60s..." -ForegroundColor Yellow
        Start-Sleep -Seconds 60
    } else {
        Write-Host "[$timestamp] #$attempt - $result" -ForegroundColor Red; Start-Sleep -Seconds 30
    }
}

Write-Host "[1] Waiting for instance to reach running state..." -ForegroundColor Yellow
aws ec2 wait instance-running --instance-ids $INSTANCE_ID --region $REGION
$PUBLIC_IP = aws ec2 describe-instances --instance-ids $INSTANCE_ID --region $REGION --query "Reservations[0].Instances[0].PublicIpAddress" --output text
Write-Host "    Public IP: $PUBLIC_IP" -ForegroundColor Green
Set-Content -Path "$LOCAL_DIR\.aws_public_ip.txt" -Value $PUBLIC_IP.Trim()
Write-Host "    Waiting 90s for SSH daemon..." -ForegroundColor Gray; Start-Sleep -Seconds 90

Write-Host "[2] Testing SSH connection..." -ForegroundColor Yellow
icacls $KEY_FILE /grant:r "${env:USERNAME}:F" /inheritance:r 2>$null | Out-Null
for ($i=1; $i -le 10; $i++) {
    $t = ssh -i $KEY_FILE -o "StrictHostKeyChecking=no" -o "ConnectTimeout=15" "${SSH_USER}@${PUBLIC_IP}" "echo SSH_OK" 2>&1
    if ($t -match "SSH_OK") { Write-Host "    SSH OK!" -ForegroundColor Green; break }
    Write-Host "    Attempt $i - waiting 20s..." -ForegroundColor Gray; Start-Sleep -Seconds 20
}

Write-Host "[3] Uploading training files..." -ForegroundColor Yellow
$ZIP = "$env:TEMP\ppe_train.zip"
Compress-Archive -Path "$LOCAL_DIR\train" -DestinationPath $ZIP -Force
Compress-Archive -Path "$LOCAL_DIR\utils" -DestinationPath $ZIP -Update
Compress-Archive -Path "$LOCAL_DIR\yolo11s.pt" -DestinationPath $ZIP -Update
scp -i $KEY_FILE -o "StrictHostKeyChecking=no" $ZIP "${SSH_USER}@${PUBLIC_IP}:/home/${SSH_USER}/ppe_train.zip"
Write-Host "    Upload complete!" -ForegroundColor Green

Write-Host "[4] Setting up environment..." -ForegroundColor Yellow
$setup = 'set -e; mkdir -p ~/ppe_monitor; cd ~/ppe_monitor; unzip -o ~/ppe_train.zip; pip install --quiet ultralytics 2>&1 | tail -3; sed -i "s|path:.*|path: /home/ec2-user/ppe_monitor/train/data/ppe_dataset|g" train/dataset.yaml; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; echo SETUP_COMPLETE'
ssh -i $KEY_FILE -o "StrictHostKeyChecking=no" "${SSH_USER}@${PUBLIC_IP}" $setup
Write-Host "    Setup complete!" -ForegroundColor Green

Write-Host "[5] Starting YOLOv11 training in tmux..." -ForegroundColor Yellow
$train = 'tmux new-session -d -s yolo_train "cd ~/ppe_monitor && python3 train/train.py --model yolo11s.pt --epochs 100 --batch 16 --device 0 2>&1 | tee training.log; echo DONE >> training.log"; sleep 1; tmux ls'
ssh -i $KEY_FILE -o "StrictHostKeyChecking=no" "${SSH_USER}@${PUBLIC_IP}" $train

Write-Host "" 
Write-Host "================================================" -ForegroundColor Green
Write-Host "  TRAINING IS LIVE ON AWS GPU!" -ForegroundColor Green
Write-Host "================================================" -ForegroundColor Green
Write-Host "  Instance : $INSTANCE_ID  |  Region: $REGION" -ForegroundColor Cyan
Write-Host "  IP       : $PUBLIC_IP" -ForegroundColor Cyan
Write-Host "  GPU      : NVIDIA T4 16GB  |  Cost: ~$0.75/hr" -ForegroundColor Cyan
Write-Host ""
Write-Host "  Monitor:  ssh -i ppe-training-key-v2.pem ${SSH_USER}@${PUBLIC_IP}" -ForegroundColor Yellow
Write-Host "            tmux attach -t yolo_train" -ForegroundColor White
Write-Host "  Live log: ssh -i ppe-training-key-v2.pem ${SSH_USER}@${PUBLIC_IP} 'tail -f ~/ppe_monitor/training.log'" -ForegroundColor White
Write-Host ""
Write-Host "  STOP when done:  aws ec2 stop-instances --instance-ids $INSTANCE_ID --region $REGION" -ForegroundColor Red
