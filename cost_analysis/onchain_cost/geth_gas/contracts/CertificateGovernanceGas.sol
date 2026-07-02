// SPDX-License-Identifier: GPL-3.0
pragma solidity ^0.8.20;

contract TDSNA_CertificateRefGas {
    uint256 constant kindDataStorageCertificate = 1;
    uint256 constant kindDataAccessCertificate = 2;

    struct DataSharingRequest {
        uint256 serialNumber;
        address requestor;
        uint256 kindOfCertificate;
        uint256 dataSize;
        uint256 amount;
        string extensionData;
    }

    DataSharingRequest[] public DataSharingRequests;
    uint256 public DataSharingRequestsNum;
    mapping(uint256 => bool) public DataSharingRequestsHandled;

    bytes32 private constant EIP712_DOMAIN_TYPEHASH =
        keccak256("EIP712Domain(string name,string version,uint256 chainId,address verifyingContract)");
    bytes32 private constant COMMIT_INTENT_TYPEHASH =
        keccak256("CommitIntent(bytes32 commitment,uint256 nonce,uint256 expiry)");
    bytes32 public immutable DOMAIN_SEPARATOR;

    address payable public protocolTreasury;

    struct CommitSlot {
        bytes32 commitment;
        uint256 revealDeadlineBlock;
        uint256 commitBlock;
        uint256 depositWei;
        bool active;
    }

    mapping(address => CommitSlot) public activeCommit;
    mapping(address => uint256) public userNonces;
    mapping(bytes32 => address) public contentOwner;
    mapping(uint256 => bool) public revealedRequest;

    event Committed(address indexed holder, bytes32 indexed commitment, uint256 deadline, uint256 depositWei);
    event Revealed(address indexed holder, bytes32 indexed contentHash, uint256 indexed serial, uint256 kind);
    event ExpiredSwept(address indexed holder, uint256 forfeitedWei, address indexed treasury);
    event dataSharingRequestEvt(
        address indexed requestor,
        uint256 kindOfCertificate,
        uint256 dataSize,
        uint256 amount,
        string extensionData
    );

    constructor(address payable treasury) {
        require(treasury != address(0), "zero treasury");
        protocolTreasury = treasury;
        DOMAIN_SEPARATOR = keccak256(abi.encode(
            EIP712_DOMAIN_TYPEHASH,
            keccak256(bytes("TDSNA_CertificateRef")),
            keccak256(bytes("1")),
            block.chainid,
            address(this)
        ));
    }

    function commit(bytes32 commitment, uint256 revealDeadlineBlock) external payable {
        require(commitment != bytes32(0), "empty commitment");
        require(revealDeadlineBlock > block.number, "deadline must be future block");
        require(msg.value > 0, "deposit required");
        require(!activeCommit[msg.sender].active, "existing active commit");

        activeCommit[msg.sender] = CommitSlot({
            commitment: commitment,
            revealDeadlineBlock: revealDeadlineBlock,
            commitBlock: block.number,
            depositWei: msg.value,
            active: true
        });

        emit Committed(msg.sender, commitment, revealDeadlineBlock, msg.value);
    }

    function reveal(
        bytes32 contentHash,
        uint256 kind,
        uint256 dataSize,
        uint256 amountWei,
        uint256 salt,
        uint256 revealDeadlineBlock,
        string memory extensionData,
        uint8 v,
        bytes32 r,
        bytes32 s
    ) external {
        CommitSlot storage slot = activeCommit[msg.sender];
        require(slot.active, "no active commit");
        require(block.number > slot.commitBlock, "reveal must wait one block");
        require(block.number <= slot.revealDeadlineBlock, "commit expired");

        bytes32 recomputed = keccak256(abi.encodePacked(
            msg.sender,
            contentHash,
            kind,
            dataSize,
            amountWei,
            salt,
            revealDeadlineBlock
        ));
        require(recomputed == slot.commitment, "commitment mismatch");
        require(amountWei == slot.depositWei, "amount != deposit");
        require(revealDeadlineBlock == slot.revealDeadlineBlock, "deadline mismatch");
        require(kind == kindDataStorageCertificate || kind == kindDataAccessCertificate, "invalid kind");
        require(dataSize > 0, "invalid data size");

        bytes32 structHash = keccak256(abi.encode(
            COMMIT_INTENT_TYPEHASH,
            recomputed,
            userNonces[msg.sender],
            revealDeadlineBlock
        ));
        bytes32 digest = keccak256(abi.encodePacked("\x19\x01", DOMAIN_SEPARATOR, structHash));
        address signer = ecrecover(digest, v, r, s);
        require(signer != address(0) && signer == msg.sender, "invalid EIP-712 signature");

        address existing = contentOwner[contentHash];
        if (existing == address(0)) {
            contentOwner[contentHash] = msg.sender;
        } else {
            require(existing == msg.sender, "contentHash owned by another");
        }

        slot.active = false;
        slot.commitment = bytes32(0);
        slot.commitBlock = 0;
        slot.depositWei = 0;
        userNonces[msg.sender]++;

        uint256 serial = DataSharingRequestsNum;
        DataSharingRequests.push(DataSharingRequest(
            serial,
            msg.sender,
            kind,
            dataSize,
            amountWei,
            extensionData
        ));
        DataSharingRequestsHandled[serial] = false;
        revealedRequest[serial] = true;
        DataSharingRequestsNum++;

        emit Revealed(msg.sender, contentHash, serial, kind);
        emit dataSharingRequestEvt(msg.sender, kind, dataSize, amountWei, extensionData);
    }

    function sweepExpiredCommit(address holder) external {
        CommitSlot storage slot = activeCommit[holder];
        require(slot.active, "no active commit");
        require(block.number > slot.revealDeadlineBlock, "not yet expired");

        uint256 forfeited = slot.depositWei;
        slot.active = false;
        slot.commitment = bytes32(0);
        slot.commitBlock = 0;
        slot.depositWei = 0;

        (bool ok, ) = protocolTreasury.call{value: forfeited}("");
        require(ok, "treasury transfer failed");

        emit ExpiredSwept(holder, forfeited, protocolTreasury);
    }
}
