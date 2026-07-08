// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title StandardToken
 * @dev A hardened ERC-20 token implementation with:
 *      - Zero-address transfer guards
 *      - increaseAllowance / decreaseAllowance to mitigate approve front-running
 *      - IERC20 interface compliance
 */

/// @dev Standard ERC-20 interface as defined in EIP-20.
interface IERC20 {
    function totalSupply() external view returns (uint256);
    function balanceOf(address account) external view returns (uint256);
    function transfer(address to, uint256 value) external returns (bool);
    function allowance(address owner, address spender) external view returns (uint256);
    function approve(address spender, uint256 value) external returns (bool);
    function transferFrom(address from, address to, uint256 value) external returns (bool);

    event Transfer(address indexed from, address indexed to, uint256 value);
    event Approval(address indexed owner, address indexed spender, uint256 value);
}

contract StandardToken is IERC20 {

    // ── Token Metadata ──────────────────────────────────────────────────
    string public name;
    string public symbol;
    uint8 public decimals;
    uint256 public override totalSupply;

    // ── Storage Mappings ────────────────────────────────────────────────
    mapping(address => uint256) public override balanceOf;
    mapping(address => mapping(address => uint256)) public override allowance;

    // ── Constructor ─────────────────────────────────────────────────────
    constructor(string memory _name, string memory _symbol, uint256 _initialSupply) {
        name = _name;
        symbol = _symbol;
        decimals = 18;

        totalSupply = _initialSupply * 10 ** uint256(decimals);
        balanceOf[msg.sender] = totalSupply;

        emit Transfer(address(0), msg.sender, totalSupply);
    }

    // ── Direct Transfer ─────────────────────────────────────────────────
    function transfer(address _to, uint256 _value) public override returns (bool) {
        require(_to != address(0), "Transfer to zero address");
        require(balanceOf[msg.sender] >= _value, "Insufficient balance");

        balanceOf[msg.sender] -= _value;
        balanceOf[_to] += _value;

        emit Transfer(msg.sender, _to, _value);
        return true;
    }

    // ── Approve Spender ─────────────────────────────────────────────────
    function approve(address _spender, uint256 _value) public override returns (bool) {
        require(_spender != address(0), "Approve to zero address");

        allowance[msg.sender][_spender] = _value;
        emit Approval(msg.sender, _spender, _value);
        return true;
    }

    // ── Delegated Transfer ──────────────────────────────────────────────
    function transferFrom(address _from, address _to, uint256 _value) public override returns (bool) {
        require(_to != address(0), "Transfer to zero address");
        require(balanceOf[_from] >= _value, "Source balance insufficient");
        require(allowance[_from][msg.sender] >= _value, "Allowance exceeded");

        balanceOf[_from] -= _value;
        balanceOf[_to] += _value;
        allowance[_from][msg.sender] -= _value;

        emit Transfer(_from, _to, _value);
        return true;
    }

    // ── Allowance Helpers (mitigate approve front-running) ──────────────
    function increaseAllowance(address _spender, uint256 _addedValue) public returns (bool) {
        require(_spender != address(0), "Approve to zero address");

        allowance[msg.sender][_spender] += _addedValue;
        emit Approval(msg.sender, _spender, allowance[msg.sender][_spender]);
        return true;
    }

    function decreaseAllowance(address _spender, uint256 _subtractedValue) public returns (bool) {
        uint256 current = allowance[msg.sender][_spender];
        require(current >= _subtractedValue, "Decreased allowance below zero");

        allowance[msg.sender][_spender] = current - _subtractedValue;
        emit Approval(msg.sender, _spender, allowance[msg.sender][_spender]);
        return true;
    }
}
