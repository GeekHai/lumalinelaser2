#pragma once
#include <map>
#include <string>
#include <vector>
#include "types.h"

//该文件声明纯业务类 WarehouseServer。它不知道 JSON-RPC、HTTP 或客户端连接器，只管理一个以商品 ID 为键的 std::map。

class WarehouseServer {
public:
  WarehouseServer() :
    products() {}

  bool AddProduct(const Product &p);
  const Product& GetProduct(const std::string& id);
  std::vector<Product> AllProducts();

private:
  std::map<std::string, Product> products;
};

