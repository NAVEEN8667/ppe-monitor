$env:PATH = [System.Environment]::GetEnvironmentVariable("PATH","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("PATH","User")

$INSTANCE_ID = aws ec2 run-instances `
    --image-id ami-014b86ee22770837a `
    --instance-type g4dn.xlarge `
    --key-name ppe-training-key-v2 `
    --security-groups ppe-training-sg `
    --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=60,VolumeType=gp3}" `
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=ppe-yolo-training}]" `
    --region us-east-1 `
    --query "Instances[0].InstanceId" `
    --output text

Write-Host "Launched Instance: $INSTANCE_ID"
Set-Content -Path "d:\edu\finalyr\praneetha\ppe_monitor\.aws_instance_id.txt" -Value $INSTANCE_ID.Trim()
