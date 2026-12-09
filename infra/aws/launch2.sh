#!/bin/bash
# usage: launch.sh <name-tag> <userdata-file> [root-gb]  -> prints instance id + type + az
export AWS_ACCESS_KEY_ID="$GETKITE_AWS_ACCESS_KEY_ID" AWS_SECRET_ACCESS_KEY="$GETKITE_AWS_SECRET_ACCESS_KEY" AWS_DEFAULT_REGION="$GETKITE_AWS_REGION"
NAME=$1; UD=$2; GB=${3:-100}
SUBNETS=$(aws ec2 describe-subnets --filters Name=default-for-az,Values=true --query 'Subnets[].[SubnetId,AvailabilityZone]' --output text)
[ "$MARKET" = ondemand ] && MKT= || MKT=--instance-market-options='MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}'
for TYPE in ${TYPES:-g6.xlarge g5.xlarge g6.2xlarge g5.2xlarge g4dn.xlarge}; do
  while read SUB AZ; do
    OUT=$(aws ec2 run-instances --image-id ${AMI:-ami-012ba162b9cd2729c} --instance-type $TYPE --subnet-id $SUB \
      $MKT \
      --instance-initiated-shutdown-behavior terminate --user-data file://$UD \
      --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=$GB,VolumeType=gp3,DeleteOnTermination=true}" \
      --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME},{Key=project,Value=pawn-experiments}]" \
      --query 'Instances[0].InstanceId' --output text 2>&1)
    if [[ $OUT == i-* ]]; then echo "$OUT $TYPE $AZ"; exit 0; fi
    echo "  $TYPE $AZ: $(echo $OUT | grep -oE '\(([A-Za-z]+)\)' | head -1)" >&2
  done <<< "$SUBNETS"
done
exit 1
